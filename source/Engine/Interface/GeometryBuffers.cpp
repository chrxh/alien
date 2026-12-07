#include "GeometryBuffers.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

uint64_t ShadowGridLayout::getNumNodes() const
{
    return static_cast<uint64_t>(std::max(size.x, 0)) * static_cast<uint64_t>(std::max(size.y, 0));
}

uint64_t GeometryBufferLayout::getNumElements(NumRenderObjects const& numObjects, GeometryBufferType type)
{
    switch (type) {
    case GeometryBufferType_Objects:
        return numObjects.objects;
    case GeometryBufferType_FluidParticles:
        return numObjects.fluidParticles;
    case GeometryBufferType_Locations:
        return numObjects.locations;
    case GeometryBufferType_SelectedObjects:
        return numObjects.selectedObjects;
    case GeometryBufferType_LineIndices:
        return numObjects.lineIndices;
    case GeometryBufferType_TriangleIndices:
        return numObjects.triangleIndices;
    case GeometryBufferType_SelectedConnections:
        return numObjects.connectionArrowVertices;
    case GeometryBufferType_AttackEvents:
        return numObjects.attackEventVertices;
    case GeometryBufferType_DetonationEvents:
        return numObjects.detonationEventVertices;
    case GeometryBufferType_ShadowGrid:
        return numObjects.shadowGridNodes;
    default:
        throw std::runtime_error("Invalid geometry buffer type.");
    }
}

void _GeometryBuffers::updateNumObjects(NumRenderObjects numRenderObjects, ShadowGridLayout const& shadowGridLayout)
{
    numRenderObjects.shadowGridNodes = shadowGridLayout.getNumNodes();
    for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type) {
        auto numElements = GeometryBufferLayout::getNumElements(numRenderObjects, type);
        auto& capacity = _capacities.at(type);
        if (numElements >= capacity) {
            auto newCapacity = std::max(numElements * 2, GeometryBufferLayout::MinCapacities.at(type));
            reallocate(type, newCapacity * GeometryBufferLayout::ElementSizes.at(type));
            capacity = newCapacity;
            ++_allocationIds.at(type);
        }
    }
    _numObjects = numRenderObjects;
    _shadowGridLayout = shadowGridLayout;
}

NumRenderObjects _GeometryBuffers::getNumObjects() const
{
    return _numObjects;
}

ShadowGridLayout const& _GeometryBuffers::getShadowGridLayout() const
{
    return _shadowGridLayout;
}

uint64_t _GeometryBuffers::getAllocationId(GeometryBufferType type) const
{
    return _allocationIds.at(type);
}

uint64_t _GeometryBuffers::getCapacity(GeometryBufferType type) const
{
    return _capacities.at(type);
}

void _GeometryBuffers::setBufferCapacity(GeometryBufferType type, uint64_t capacity)
{
    _capacities.at(type) = capacity;
    ++_allocationIds.at(type);
}

void _GeometryBuffers::setObjectCounts(NumRenderObjects counts, ShadowGridLayout const& shadowGrid)
{
    counts.shadowGridNodes = shadowGrid.getNumNodes();
    for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type)
    {
        if (GeometryBufferLayout::getNumElements(counts, type) > getCapacity(type))
        {
            throw std::out_of_range("Geometry counts exceed the current allocation.");
        }
    }
    _numObjects = counts;
    _shadowGridLayout = shadowGrid;
}

template <typename T>
std::vector<T> _GeometryBuffers::downloadElements(GeometryBufferType type) const
{
    std::vector<T> result(GeometryBufferLayout::getNumElements(_numObjects, type));
    if (!result.empty()) {
        download(type, result.data(), result.size() * sizeof(T));
    }
    return result;
}

std::vector<ObjectVertexData> _GeometryBuffers::getCellData() const
{
    return downloadElements<ObjectVertexData>(GeometryBufferType_Objects);
}

std::vector<FluidParticleVertexData> _GeometryBuffers::getFluidParticleData() const
{
    return downloadElements<FluidParticleVertexData>(GeometryBufferType_FluidParticles);
}

std::vector<LocationVertexData> _GeometryBuffers::getLocationData() const
{
    return downloadElements<LocationVertexData>(GeometryBufferType_Locations);
}

std::vector<SelectedObjectVertexData> _GeometryBuffers::getSelectedObjectData() const
{
    return downloadElements<SelectedObjectVertexData>(GeometryBufferType_SelectedObjects);
}

std::vector<unsigned int> _GeometryBuffers::getLineIndices() const
{
    return downloadElements<unsigned int>(GeometryBufferType_LineIndices);
}

std::vector<unsigned int> _GeometryBuffers::getTriangleIndices() const
{
    return downloadElements<unsigned int>(GeometryBufferType_TriangleIndices);
}

std::vector<ConnectionArrowVertexData> _GeometryBuffers::getSelectedConnectionData() const
{
    return downloadElements<ConnectionArrowVertexData>(GeometryBufferType_SelectedConnections);
}

std::vector<AttackEventVertexData> _GeometryBuffers::getAttackEventData() const
{
    return downloadElements<AttackEventVertexData>(GeometryBufferType_AttackEvents);
}

std::vector<DetonationEventVertexData> _GeometryBuffers::getDetonationEventData() const
{
    return downloadElements<DetonationEventVertexData>(GeometryBufferType_DetonationEvents);
}

std::vector<ShadowGridNodeData> _GeometryBuffers::getShadowGridData() const
{
    return downloadElements<ShadowGridNodeData>(GeometryBufferType_ShadowGrid);
}

GeometryBuffers _HostGeometryBuffers::create()
{
    return GeometryBuffers(new _HostGeometryBuffers());
}

bool _HostGeometryBuffers::isMemoryShareable() const
{
    return false;
}

SharedGeometryMemory _HostGeometryBuffers::shareMemory(GeometryBufferType type)
{
    throw std::runtime_error("Host geometry buffers cannot be shared.");
}

void _HostGeometryBuffers::upload(GeometryBufferType type, void const* data, uint64_t sizeInBytes)
{
    std::memcpy(_buffers.at(type).data(), data, sizeInBytes);
}

void _HostGeometryBuffers::download(GeometryBufferType type, void* data, uint64_t sizeInBytes) const
{
    std::memcpy(data, _buffers.at(type).data(), sizeInBytes);
}

void _HostGeometryBuffers::reallocate(GeometryBufferType type, uint64_t sizeInBytes)
{
    _buffers.at(type).resize(sizeInBytes);
}

GeometryBuffers _HostGeometryViewBuffers::create()
{
    return GeometryBuffers(new _HostGeometryViewBuffers());
}

bool _HostGeometryViewBuffers::isMemoryShareable() const
{
    return false;
}

SharedGeometryMemory _HostGeometryViewBuffers::shareMemory(GeometryBufferType type)
{
    throw std::runtime_error("Host geometry views cannot be shared with the GPU.");
}

void _HostGeometryViewBuffers::upload(GeometryBufferType type, void const* data, uint64_t sizeInBytes)
{
    auto& plane = _planes.at(type);
    plane.owned.resize(sizeInBytes);
    if (sizeInBytes != 0)
    {
        std::memcpy(plane.owned.data(), data, sizeInBytes);
    }
    plane.borrowed = {};
    plane.owner.reset();
    plane.allocationSize = 0;
}

void _HostGeometryViewBuffers::download(GeometryBufferType type, void* data, uint64_t sizeInBytes) const
{
    auto const& plane = _planes.at(type);
    auto source = plane.owner ? plane.borrowed : std::span<std::byte const>(plane.owned);
    if (sizeInBytes > source.size())
    {
        throw std::out_of_range("Geometry download exceeds the available snapshot data.");
    }
    if (sizeInBytes != 0)
    {
        std::memcpy(data, source.data(), sizeInBytes);
    }
}

void _HostGeometryViewBuffers::borrowData(
    GeometryBufferType type, std::span<std::byte const> data, std::shared_ptr<void const> owner, uint64_t allocationSize)
{
    if ((!data.empty() && !owner) || (allocationSize != 0 && allocationSize < data.size()))
    {
        throw std::invalid_argument("Borrowed geometry requires a lifetime owner.");
    }
    auto& plane = _planes.at(type);
    std::vector<std::byte>().swap(plane.owned);
    plane.borrowed = data;
    plane.owner = std::move(owner);
    plane.allocationSize = allocationSize;
}

_HostGeometryViewBuffers::BorrowedMemory _HostGeometryViewBuffers::getBorrowedMemory(GeometryBufferType type) const
{
    auto const& plane = _planes.at(type);
    return {plane.borrowed, plane.allocationSize, plane.owner};
}

void _HostGeometryViewBuffers::clearBorrowedData()
{
    for (auto& plane : _planes)
    {
        plane.borrowed = {};
        plane.owner.reset();
        plane.allocationSize = 0;
    }
}

void _HostGeometryViewBuffers::reallocate(GeometryBufferType type, uint64_t sizeInBytes)
{
    auto& plane = _planes.at(type);
    plane.borrowed = {};
    plane.owner.reset();
    plane.allocationSize = 0;
}
