#include "SimulationFacade.h"

#include <Data/Descs.h>
#include <Data/ContentSource.h>

SimulationFacade _SimulationFacade::_instance;

SimulationFacade _SimulationFacade::get()
{
    return _instance;
}

void _SimulationFacade::readSimulationData(std::function<void(ContentDesc const&)> const& reader)
{
    auto data = getSimulationData();
    reader(data);
}

void _SimulationFacade::setSimulationDataOwned(ContentDesc dataToUpdate)
{
    setSimulationData(dataToUpdate);
}

void _SimulationFacade::readContentSource(std::function<void(ContentSource const&)> const& reader)
{
    readSimulationData([&](ContentDesc const& content)
    {
        DescContentSource source(content);
        reader(source);
    });
}

void _SimulationFacade::setContentSource(ContentSource const& source)
{
    setSimulationDataOwned(source.readAll());
}
