#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <iosfwd>

#include <Data/ContentSource.h>

class ContentSpool final : public ContentSource
{
public:
    static std::shared_ptr<ContentSpool> fromSimulationFile(std::filesystem::path const& filename, SimulationDesc& metadata);
    static std::shared_ptr<ContentSpool> fromSimulationString(std::string const& bytes, SimulationDesc& metadata);
    static std::shared_ptr<ContentSpool> fromSnapshot(std::istream& input);
    ~ContentSpool() override;

    std::size_t getNumObjects() const override;
    std::size_t getNumEnergies() const override;
    std::size_t getNumCreatures() const override;
    std::size_t getNumGenomes() const override;
    void forEachObject(std::function<void(ObjectDesc const&)> const& visitor) const override;
    void forEachEnergy(std::function<void(EnergyDesc const&)> const& visitor) const override;
    void forEachCreature(std::function<void(CreatureDesc const&)> const& visitor) const override;
    void forEachGenome(std::function<void(GenomeDesc const&)> const& visitor) const override;

private:
    class Writer;
    ContentSpool();
    template <typename T, typename Reader>
    void read(std::size_t kind, Reader reader, std::function<void(T const&)> const& visitor) const;
    std::filesystem::path path(std::size_t kind) const;
    std::filesystem::path _directory;
    std::array<std::size_t, 4> _counts{};
    std::array<std::uintmax_t, 4> _sizes{};
};
