#pragma once

#include <optional>
#include <string>
#include <vector>

#include <Data/Descs.h>

#include <Engine/Interface/Definitions.h>

#include "Definitions.h"

class _InspectionWindow
{
public:
    _InspectionWindow(uint64_t entityId, RealVector2D const& initialPos, bool creatureMode);
    ~_InspectionWindow();

    void process();

    bool isClosed() const;
    uint64_t getId() const;
    RealVector2D getInitialPos() const;

private:
    bool isExtendedObject() const;
    bool isSpawningPoint() const;
    std::string generateTitle() const;

    void processObject(ExtendedObjectDesc& extendedObject);
    void processCreature(ExtendedObjectDesc& extendedObject);
    void processParticle(EnergyDesc particle);
    void processSpawningPoint(SpawningPointDesc spawningPoint);
    void processSpawningPointAppearanceNode(SpawningPointDesc& spawningPoint);
    void processSpawningPointPropertiesNode(SpawningPointDesc& spawningPoint);
    void processSpawningPointGenomesNode(SpawningPointDesc& spawningPoint);
    void applyPendingSignalEntries(ExtendedObjectDesc& extendedObject);

    void processObjectNode(ObjectDesc& object);
    void processElasticSolidNode(ObjectDesc& object);
    void processRigidSolidNode(ObjectDesc& object);
    void processFluidNode(ObjectDesc& object);
    void processFreeCellNode(ObjectDesc& object);
    void processCellNode(ObjectDesc& object, std::optional<GenomeDesc> const& genome);
    void processCreatureNode(ExtendedObjectDesc& extendedObject);
    void processCreatureProperties(ExtendedObjectDesc& extendedObject);
    void processRawEnergyNode(CellDesc& cell);
    void processNeuralActivityNode(CellDesc& cell);
    void processNeuralNetNode(ObjectDesc& object);
    void processCellTypeNode(CellDesc& cell, std::optional<GenomeDesc> const& genome);
    void processConstructorNode(ConstructorDesc& constructor, std::optional<GenomeDesc> const& genome);

    float calcWindowWidth() const;

    RealVector2D _initialPos;

    bool _on = true;
    uint64_t _entityId = 0;
    bool _creatureMode = false;
    bool _isFirstFrame = true;
    std::optional<std::vector<SignalEntryDesc>> _pendingSignalEntries;

    NeuralNetEditorWidget _neuralNetWidget;

    static std::optional<float> _savedScrollY;
};
