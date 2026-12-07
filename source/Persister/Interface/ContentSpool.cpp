#include "ContentSpool.h"

#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

#include "SerializerService.h"

ContentSpool::ContentSpool()
{
    std::random_device random;
    for (int attempt = 0; attempt < 10; ++attempt)
    {
        std::ostringstream name;
        name << "alien-content-spool-" << std::hex;
        for (int i = 0; i < 4; ++i)
        {
            name << std::setw(8) << std::setfill('0') << random();
        }
        auto directory = std::filesystem::temp_directory_path() / name.str();
        if (std::filesystem::create_directory(directory))
        {
            _directory = directory;
            try
            {
                std::filesystem::permissions(_directory, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace);
            }
            catch (...)
            {
                std::filesystem::remove_all(_directory);
                throw;
            }
            return;
        }
    }
    throw std::runtime_error("Could not create a simulation content spool");
}

ContentSpool::~ContentSpool()
{
    std::error_code error;
    std::filesystem::remove_all(_directory, error);
}

std::filesystem::path ContentSpool::path(std::size_t kind) const
{
    return _directory / (std::to_string(kind) + ".bin");
}

class ContentSpool::Writer final : public ContentSink
{
public:
    explicit Writer(ContentSpool& spool)
        : _spool(spool)
    {
        for (std::size_t i = 0; i < _files.size(); ++i)
        {
            _files.at(i).exceptions(std::ios::failbit | std::ios::badbit);
            _files.at(i).open(spool.path(i), std::ios::binary | std::ios::trunc);
        }
    }
    void beginObjects(std::size_t count) override
    {
        begin(0, count);
    }
    void beginEnergies(std::size_t count) override
    {
        begin(1, count);
    }
    void beginCreatures(std::size_t count) override
    {
        begin(2, count);
    }
    void beginGenomes(std::size_t count) override
    {
        begin(3, count);
    }
    void object(ObjectDesc const& value) override
    {
        entry(0);
        SerializerService::get().serializeObjectRecord(value, _files.at(0));
    }
    void energy(EnergyDesc const& value) override
    {
        entry(1);
        SerializerService::get().serializeEnergyRecord(value, _files.at(1));
    }
    void creature(CreatureDesc const& value) override
    {
        entry(2);
        SerializerService::get().serializeCreatureRecord(value, _files.at(2));
    }
    void genome(GenomeDesc const& value) override
    {
        entry(3);
        SerializerService::get().serializeGenomeRecord(value, _files.at(3));
    }
    void finish()
    {
        if (_written != _spool._counts)
        {
            throw std::runtime_error("The simulation content stream is incomplete");
        }
        for (std::size_t i = 0; i < _files.size(); ++i)
        {
            _files.at(i).close();
            _spool._sizes.at(i) = std::filesystem::file_size(_spool.path(i));
        }
    }

private:
    void begin(std::size_t kind, std::size_t count)
    {
        if (_begun.at(kind))
        {
            throw std::runtime_error("The simulation stream declares a record collection twice");
        }
        _begun.at(kind) = true;
        _spool._counts.at(kind) = count;
    }
    void entry(std::size_t kind)
    {
        if (!_begun.at(kind) || _written.at(kind) >= _spool._counts.at(kind))
        {
            throw std::runtime_error("The simulation content record count does not match its declaration");
        }
        ++_written.at(kind);
    }
    ContentSpool& _spool;
    std::array<std::ofstream, 4> _files;
    std::array<std::size_t, 4> _written{};
    std::array<bool, 4> _begun{};
};

std::shared_ptr<ContentSpool> ContentSpool::fromSimulationFile(std::filesystem::path const& filename, SimulationDesc& metadata)
{
    auto result = std::shared_ptr<ContentSpool>(new ContentSpool);
    Writer writer(*result);
    SimulationDesc parsed;
    if (!SerializerService::get().deserializeSimulationToSink(parsed, writer, filename))
    {
        throw std::runtime_error("Could not decode the simulation content stream");
    }
    writer.finish();
    metadata = std::move(parsed);
    return result;
}

std::shared_ptr<ContentSpool> ContentSpool::fromSimulationString(std::string const& bytes, SimulationDesc& metadata)
{
    auto result = std::shared_ptr<ContentSpool>(new ContentSpool);
    Writer writer(*result);
    SimulationDesc parsed;
    if (!SerializerService::get().deserializeSimulationStringToSink(parsed, writer, bytes))
    {
        throw std::runtime_error("Could not decode the downloaded simulation content stream");
    }
    writer.finish();
    metadata = std::move(parsed);
    return result;
}

std::shared_ptr<ContentSpool> ContentSpool::fromSnapshot(std::istream& input)
{
    auto result = std::shared_ptr<ContentSpool>(new ContentSpool);
    Writer writer(*result);
    SerializerService::get().deserializeContentSnapshot(writer, input);
    writer.finish();
    return result;
}

std::size_t ContentSpool::getNumObjects() const
{
    return _counts.at(0);
}
std::size_t ContentSpool::getNumEnergies() const
{
    return _counts.at(1);
}
std::size_t ContentSpool::getNumCreatures() const
{
    return _counts.at(2);
}
std::size_t ContentSpool::getNumGenomes() const
{
    return _counts.at(3);
}

template <typename T, typename Reader>
void ContentSpool::read(std::size_t kind, Reader reader, std::function<void(T const&)> const& visitor) const
{
    if (std::filesystem::file_size(path(kind)) != _sizes.at(kind))
    {
        throw std::runtime_error("A simulation spool changed after decoding");
    }
    std::ifstream file(path(kind), std::ios::binary);
    if (!file)
    {
        throw std::runtime_error("Could not read the simulation content spool");
    }
    for (std::size_t i = 0; i < _counts.at(kind); ++i)
    {
        auto value = reader(file);
        visitor(value);
    }
    if (file.peek() != std::char_traits<char>::eof())
    {
        throw std::runtime_error("The simulation content spool contains trailing records");
    }
}

void ContentSpool::forEachObject(std::function<void(ObjectDesc const&)> const& visitor) const
{
    read<ObjectDesc>(0, [](auto& input) { return SerializerService::get().deserializeObjectRecord(input); }, visitor);
}
void ContentSpool::forEachEnergy(std::function<void(EnergyDesc const&)> const& visitor) const
{
    read<EnergyDesc>(1, [](auto& input) { return SerializerService::get().deserializeEnergyRecord(input); }, visitor);
}
void ContentSpool::forEachCreature(std::function<void(CreatureDesc const&)> const& visitor) const
{
    read<CreatureDesc>(2, [](auto& input) { return SerializerService::get().deserializeCreatureRecord(input); }, visitor);
}
void ContentSpool::forEachGenome(std::function<void(GenomeDesc const&)> const& visitor) const
{
    read<GenomeDesc>(3, [](auto& input) { return SerializerService::get().deserializeGenomeRecord(input); }, visitor);
}
