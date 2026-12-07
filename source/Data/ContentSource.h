#pragma once

#include <cstddef>
#include <functional>

#include "Descs.h"

// Enumerators are synchronous, replayable, and retain record order. References are borrowed only during callbacks.
class ContentSource
{
public:
    virtual ~ContentSource() = default;
    virtual std::size_t getNumObjects() const = 0;
    virtual std::size_t getNumEnergies() const = 0;
    virtual std::size_t getNumCreatures() const = 0;
    virtual std::size_t getNumGenomes() const = 0;
    virtual void forEachObject(std::function<void(ObjectDesc const&)> const& visitor) const = 0;
    virtual void forEachEnergy(std::function<void(EnergyDesc const&)> const& visitor) const = 0;
    virtual void forEachCreature(std::function<void(CreatureDesc const&)> const& visitor) const = 0;
    virtual void forEachGenome(std::function<void(GenomeDesc const&)> const& visitor) const = 0;

    ContentDesc readAll() const
    {
        ContentDesc result;
        result._objects.reserve(getNumObjects());
        result._energies.reserve(getNumEnergies());
        result._creatures.reserve(getNumCreatures());
        result._genomes.reserve(getNumGenomes());
        forEachObject([&](auto const& value) { result._objects.push_back(value); });
        forEachEnergy([&](auto const& value) { result._energies.push_back(value); });
        forEachCreature([&](auto const& value) { result._creatures.push_back(value); });
        forEachGenome([&](auto const& value) { result._genomes.push_back(value); });
        return result;
    }
};

class ContentSink
{
public:
    virtual ~ContentSink() = default;
    virtual void beginObjects(std::size_t) = 0;
    virtual void beginEnergies(std::size_t) = 0;
    virtual void beginCreatures(std::size_t) = 0;
    virtual void beginGenomes(std::size_t) = 0;
    virtual void object(ObjectDesc const&) = 0;
    virtual void energy(EnergyDesc const&) = 0;
    virtual void creature(CreatureDesc const&) = 0;
    virtual void genome(GenomeDesc const&) = 0;
};

class DescContentSource final : public ContentSource
{
public:
    explicit DescContentSource(ContentDesc const& content)
        : _content(content)
    {
    }
    std::size_t getNumObjects() const override
    {
        return _content._objects.size();
    }
    std::size_t getNumEnergies() const override
    {
        return _content._energies.size();
    }
    std::size_t getNumCreatures() const override
    {
        return _content._creatures.size();
    }
    std::size_t getNumGenomes() const override
    {
        return _content._genomes.size();
    }
    void forEachObject(std::function<void(ObjectDesc const&)> const& visitor) const override
    {
        for (auto const& value : _content._objects)
        {
            visitor(value);
        }
    }
    void forEachEnergy(std::function<void(EnergyDesc const&)> const& visitor) const override
    {
        for (auto const& value : _content._energies)
        {
            visitor(value);
        }
    }
    void forEachCreature(std::function<void(CreatureDesc const&)> const& visitor) const override
    {
        for (auto const& value : _content._creatures)
        {
            visitor(value);
        }
    }
    void forEachGenome(std::function<void(GenomeDesc const&)> const& visitor) const override
    {
        for (auto const& value : _content._genomes)
        {
            visitor(value);
        }
    }

private:
    ContentDesc const& _content;
};
