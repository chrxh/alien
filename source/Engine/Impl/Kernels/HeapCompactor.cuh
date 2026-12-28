#pragma once

#include "SimulationData.cuh"

class HeapCompactor
{
public:
    __inline__ __host__ static uint64_t calcRequiredProcessMemory(uint64_t heapCapacity)
    {
        return calcWindowOffset(calcNumWords(heapCapacity)) + heapCapacity / MaxWindows + GranuleBytes;
    }

    __inline__ __device__ void init(SimulationData const& data)
    {
        _heap = data.entities.heap.getArray();
        _numWords = calcNumWords(data.entities.heap.getNumEntries());
        _numSections = calcNumSections(_numWords);

        auto processMemory = data.processMemory.getArray();
        _liveGranules = reinterpret_cast<uint32_t*>(processMemory);
        _visitedGranules = _liveGranules + _numWords;
        _wordOffsets = _visitedGranules + _numWords;
        _sectionOffsets = _wordOffsets + _numWords;

        auto windowOffset = calcWindowOffset(_numWords);
        _window = processMemory + windowOffset;
        _numGranulesPerWindow = static_cast<uint32_t>((data.processMemory.getCapacity() - windowOffset) / GranuleBytes);
    }

    __inline__ __device__ void clearGranules() const
    {
        auto partition = calcSystemThreadPartition(_numWords);
        for (int word = partition.startIndex; word <= partition.endIndex; word += partition.step) {
            _liveGranules[word] = 0;
            _visitedGranules[word] = 0;
        }
    }

    __inline__ __device__ bool tryMarkAsLive(void const* pointer, uint64_t numBytes) const
    {
        auto firstGranule = getGranule(pointer);
        auto lastGranule = getGranule(reinterpret_cast<uint8_t const*>(pointer) + numBytes - 1);
        auto firstWord = firstGranule / GranulesPerWord;
        auto lastWord = lastGranule / GranulesPerWord;
        auto firstMask = AllGranules << (firstGranule % GranulesPerWord);
        auto lastMask = AllGranules >> (GranulesPerWord - 1 - lastGranule % GranulesPerWord);

        auto result = trySetGranules(_liveGranules[firstWord], firstWord == lastWord ? firstMask & lastMask : firstMask, firstGranule);
        for (auto word = firstWord + 1; word <= lastWord; ++word) {
            trySetGranules(_liveGranules[word], word == lastWord ? lastMask : AllGranules, 0);
        }
        return result;
    }

    __inline__ __device__ bool tryMarkAsVisited(void const* pointer) const
    {
        auto granule = getGranule(pointer);
        return trySetGranules(_visitedGranules[granule / GranulesPerWord], 1u << (granule % GranulesPerWord), granule);
    }

    __inline__ __device__ void countLiveGranulesInSections_block() const
    {
        __shared__ int numLiveGranules;

        for (int section = blockIdx.x; section < _numSections; section += gridDim.x) {
            if (0 == threadIdx.x) {
                numLiveGranules = 0;
            }
            __syncthreads();

            auto firstWord = getFirstWordOfThread(section);
            atomicAdd_block(&numLiveGranules, toInt(countLiveGranules(firstWord, firstWord + getNumWordsPerThread())));
            __syncthreads();

            if (0 == threadIdx.x) {
                _sectionOffsets[section] = numLiveGranules;
            }
            __syncthreads();
        }
    }

    __inline__ __device__ void calcSectionOffsets_oneThread() const
    {
        auto offset = 0u;
        for (int section = 0; section < _numSections; ++section) {
            auto numLiveGranules = _sectionOffsets[section];
            _sectionOffsets[section] = offset;
            offset += numLiveGranules;
        }
        _sectionOffsets[_numSections] = offset;
    }

    __inline__ __device__ void calcWordOffsets() const
    {
        for (int section = blockIdx.x; section < _numSections; section += gridDim.x) {
            auto firstWord = getFirstWordOfThread(section);
            auto lastWord = min(firstWord + getNumWordsPerThread(), _numWords);
            auto offset = _sectionOffsets[section] + countLiveGranules(section * WordsPerSection, firstWord);
            for (int word = firstWord; word < lastWord; ++word) {
                _wordOffsets[word] = offset;
                offset += __popc(_liveGranules[word]);
            }
        }
    }

    __inline__ __device__ uint64_t getNumLiveBytes() const { return toUInt64(_sectionOffsets[_numSections]) * GranuleBytes; }

    __inline__ __device__ int getNumWindows() const { return toInt((_sectionOffsets[_numSections] + _numGranulesPerWindow - 1) / _numGranulesPerWindow); }

    template <typename T>
    __inline__ __device__ T* getNewAddress(T* pointer) const
    {
        auto granule = getGranule(pointer);
        auto word = granule / GranulesPerWord;
        auto previousGranules = _liveGranules[word] & ((1u << (granule % GranulesPerWord)) - 1);
        return reinterpret_cast<T*>(getGranuleAddress(_heap, _wordOffsets[word] + __popc(previousGranules)));
    }

    __inline__ __device__ void copyLiveGranulesToWindow(int windowIndex) const
    {
        auto windowStart = static_cast<uint32_t>(windowIndex) * _numGranulesPerWindow;

        auto word = findWord(windowStart) + toInt(blockIdx.x * blockDim.x + threadIdx.x);
        for (; word < _numWords && _wordOffsets[word] < windowStart + _numGranulesPerWindow; word += toInt(gridDim.x * blockDim.x)) {
            auto newGranule = _wordOffsets[word];
            for (auto granules = _liveGranules[word]; granules != 0; granules &= granules - 1) {
                if (newGranule >= windowStart && newGranule < windowStart + _numGranulesPerWindow) {
                    auto granule = static_cast<uint32_t>(word) * GranulesPerWord + __popc((granules & (0u - granules)) - 1);
                    copyGranule(getGranuleAddress(_window, newGranule - windowStart), getGranuleAddress(_heap, granule));
                }
                ++newGranule;
            }
        }
    }

    __inline__ __device__ void copyWindowToHeap(int windowIndex) const
    {
        auto windowStart = static_cast<uint32_t>(windowIndex) * _numGranulesPerWindow;

        auto partition = calcSystemThreadPartition(min(_numGranulesPerWindow, _sectionOffsets[_numSections] - windowStart));
        for (int granule = partition.startIndex; granule <= partition.endIndex; granule += partition.step) {
            copyGranule(getGranuleAddress(_heap, windowStart + granule), getGranuleAddress(_window, granule));
        }
    }

private:
    static auto constexpr GranuleBytes = GpuMemoryAlignmentBytes;
    static auto constexpr GranulesPerWord = 32;
    static auto constexpr AllGranules = 0xffffffffu;
    static auto constexpr WordsPerSection = 1024;
    static auto constexpr MaxWindows = 32;

    __inline__ __host__ __device__ static int calcNumWords(uint64_t numBytes)
    {
        auto constexpr BytesPerWord = GranulesPerWord * GranuleBytes;
        return toInt((numBytes + BytesPerWord - 1) / BytesPerWord);
    }

    __inline__ __host__ __device__ static int calcNumSections(int numWords) { return (numWords + WordsPerSection - 1) / WordsPerSection; }

    __inline__ __host__ __device__ static uint64_t calcWindowOffset(int numWords)
    {
        auto numBytes = (toUInt64(numWords) * 3 + calcNumSections(numWords) + 1) * sizeof(uint32_t);
        return (numBytes + GranuleBytes - 1) / GranuleBytes * GranuleBytes;
    }

    __inline__ __device__ uint32_t getGranule(void const* pointer) const
    {
        return static_cast<uint32_t>((reinterpret_cast<uint8_t const*>(pointer) - _heap) / GranuleBytes);
    }

    __inline__ __device__ static uint8_t* getGranuleAddress(uint8_t* memory, uint32_t granule) { return memory + toUInt64(granule) * GranuleBytes; }

    __inline__ __device__ static void copyGranule(uint8_t* target, uint8_t const* source)
    {
        auto targetParts = reinterpret_cast<int4*>(target);
        auto sourceParts = reinterpret_cast<int4 const*>(source);
        for (int i = 0; i < GranuleBytes / toInt(sizeof(int4)); ++i) {
            targetParts[i] = sourceParts[i];
        }
    }

    __inline__ __device__ static bool trySetGranules(uint32_t& word, uint32_t mask, uint32_t firstGranule)
    {
        auto firstBit = 1u << (firstGranule % GranulesPerWord);
        return (word & mask) != mask && (atomicOr(&word, mask) & firstBit) == 0;
    }

    __inline__ __device__ static int getNumWordsPerThread() { return WordsPerSection / toInt(blockDim.x); }
    __inline__ __device__ static int getFirstWordOfThread(int section) { return section * WordsPerSection + toInt(threadIdx.x) * getNumWordsPerThread(); }

    __inline__ __device__ uint32_t countLiveGranules(int firstWord, int endWord) const
    {
        auto result = 0u;
        for (int word = firstWord; word < min(endWord, _numWords); ++word) {
            result += __popc(_liveGranules[word]);
        }
        return result;
    }

    __inline__ __device__ int findWord(uint32_t newGranule) const
    {
        auto first = 0;
        auto last = _numWords - 1;
        while (first < last) {
            auto middle = (first + last + 1) / 2;
            if (_wordOffsets[middle] <= newGranule) {
                first = middle;
            } else {
                last = middle - 1;
            }
        }
        return first;
    }

    uint8_t* _heap;
    int _numWords;
    int _numSections;
    uint32_t* _liveGranules;
    uint32_t* _visitedGranules;
    uint32_t* _wordOffsets;
    uint32_t* _sectionOffsets;
    uint8_t* _window;
    uint32_t _numGranulesPerWindow;
};
