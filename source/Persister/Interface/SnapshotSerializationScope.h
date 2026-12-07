#pragma once

#include <cereal/archives/binary.hpp>

#include "SerializationScope.h"

namespace cereal
{
    // Snapshots live only in this process, so fields can be streamed in declaration order without file-format metadata.
    template <class Archive>
    class SnapshotSerializationScope
    {
    public:
        explicit SnapshotSerializationScope(Archive& archive)
            : _archive(archive)
        {}

        template <typename T>
        void addMember(SerializationKey, T& value, T const&)
        {
            _archive(value);
        }

        template <typename T>
        void addDesc(SerializationKey, T& value)
        {
            _archive(value);
        }

        template <typename T>
        void addFixedSizeMember(SerializationKey, std::vector<T>& value, std::vector<T> const&)
        {
            _archive(value);
        }

    private:
        Archive& _archive;
    };

    inline SnapshotSerializationScope<BinaryOutputArchive> getSerializationScope(SerializationTask, BinaryOutputArchive& archive)
    {
        return SnapshotSerializationScope<BinaryOutputArchive>(archive);
    }

    inline SnapshotSerializationScope<BinaryInputArchive> getSerializationScope(SerializationTask, BinaryInputArchive& archive)
    {
        return SnapshotSerializationScope<BinaryInputArchive>(archive);
    }

    template <class Archive>
    void serialize(Archive& archive, NeuralNetWeight& value)
    {
        archive(value.rawValue);
    }
}
