#pragma once

#include <Base/Singleton.h>

#include <Data/Descs.h>

#include "Definitions.h"
#include "MainLoopEntity.h"

class InspectionController : public MainLoopEntity
{
    MAKE_SINGLETON(InspectionController);

public:
    bool areInspectionWindowsActive() const;
    void onCloseAllInspectorWindows();

    bool isObjectInspectionPossible() const;
    bool isGenomeInspectionPossible() const;
    bool isCreatureInspectionPossible() const;
    bool isSpawningPointInspectionPossible() const;
    void onInspectSelectedObjects();
    void onInspectSelectedGenomes();
    void onInspectSelectedCreatures();
    void onInspectSelectedSpawningPoints();

private:
    void init() override {}
    void process() override;
    void shutdown() override {}

    bool inspectObjects(std::vector<EntityDesc> const& entities, bool creatureMode);

    std::vector<InspectionWindow> _inspectorWindows;
};
