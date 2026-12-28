#include "MainLoopEntityController.h"

#include <ranges>

#include "GenericMessageDialog.h"

void MainLoopEntityController::registerObject(MainLoopEntity* object)
{
    _objects.emplace_back(object);
}

void MainLoopEntityController::shutdown()
{
    for (auto const& object : _objects | std::views::reverse) {
        object->shutdown();
    }
}

void MainLoopEntityController::process()
{
    for (auto const& object : _objects | std::views::reverse) {
        GenericMessageDialog::get().informationOnMemoryError(object, [&] { object->process(); });
    }
}
