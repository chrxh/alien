#include "InspectionWindow.h"

#include <ranges>
#include <variant>

#include <boost/range/adaptors.hpp>

#include <imgui.h>

#include <Fonts/IconsFontAwesome5.h>

#include <Base/Math.h>
#include <Base/NumberGenerator.h>

#include <Data/CellTypeConstants.h>
#include <Data/DescEditService.h>
#include <Data/DescValidationService.h>
#include <Data/EngineConstants.h>

#include <Engine/Interface/SimulationFacade.h>

#include "AlienGui.h"
#include "EditorModel.h"
#include "EntityAttributeHelp.h"
#include "GenomeEditorWindow.h"
#include "GenomeTabWidget.h"
#include "NeuralNetEditorWidget.h"
#include "SignalsBufferDialog.h"
#include "StyleService.h"
#include "Viewport.h"

using namespace std::string_literals;

std::optional<float> _InspectionWindow::_savedScrollY;

namespace
{
    auto constexpr CellWindowWidth = 450.0f;
    auto constexpr CreatureWindowWidth = 330.0f;
    auto constexpr ParticleWindowWidth = 350.0f;
    auto constexpr TableColumnWidth = 410.0f;
    auto constexpr TextWidth = 190.0f;

    void inspectorId(std::string const& name, uint64_t id, EntityAttribute attribute, float textWidth = TextWidth)
    {
        auto text = std::to_string(id);
        AlienGui::InputText(AlienGui::InputTextParameters().name(name).textWidth(textWidth).readOnly(true).tooltip(EntityAttributeHelp::get(attribute)), text);
    }

    void inspectorText(std::string const& name, std::string const& value, EntityAttribute attribute, float textWidth = TextWidth)
    {
        auto text = value;
        AlienGui::InputText(AlienGui::InputTextParameters().name(name).textWidth(textWidth).readOnly(true).tooltip(EntityAttributeHelp::get(attribute)), text);
    }

    void geneIndexWidget(std::optional<GenomeDesc> const& genome, int& geneIndex, EntityAttribute attribute)
    {
        if (!genome.has_value()) {
            AlienGui::InputInt(AlienGui::InputIntParameters().name("Gene index").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(attribute)), geneIndex);
            return;
        }
        std::vector<std::string> geneNames;
        for (auto const& [index, gene] : genome->_genes | boost::adaptors::indexed(0)) {
            auto text = std::to_string(index) + ": " + gene._name;
            if (index == 0) {
                text += " (root)";
            }
            geneNames.emplace_back(text);
        }
        AlienGui::Combo(
            AlienGui::ComboParameters().name("Gene index").values(geneNames).textWidth(TextWidth).tooltip(EntityAttributeHelp::get(attribute)), geneIndex);
    }

    template <typename Func>
    void processPropertiesSubNode(std::string const& idSuffix, Func&& processWidgets)
    {
        if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Properties##" + idSuffix).rank(AlienGui::TreeNodeRank::Default).defaultOpen(true))) {
            processWidgets();
        }
        AlienGui::EndTreeNode();
    }

    ObjectTypeDesc createObjectTypeDesc(ObjectType type)
    {
        switch (type) {
        case ObjectType_ElasticSolid:
            return ElasticSolidDesc();
        case ObjectType_RigidSolid:
            return RigidSolidDesc();
        case ObjectType_Fluid:
            return FluidDesc();
        case ObjectType_FreeCell:
            return FreeCellDesc();
        case ObjectType_Cell:
            return CellDesc();
        default:
            return CellDesc();
        }
    }

    CellTypeDesc createCellTypeDesc(CellType type)
    {
        switch (type) {
        case CellType_Base:
            return BaseDesc();
        case CellType_Depot:
            return DepotDesc();
        case CellType_Sensor:
            return SensorDesc();
        case CellType_Generator:
            return GeneratorDesc();
        case CellType_Attacker:
            return AttackerDesc();
        case CellType_Injector:
            return InjectorDesc();
        case CellType_Muscle:
            return MuscleDesc();
        case CellType_Defender:
            return DefenderDesc();
        case CellType_Reconnector:
            return ReconnectorDesc();
        case CellType_Detonator:
            return DetonatorDesc();
        case CellType_Digestor:
            return DigestorDesc();
        case CellType_Memory:
            return MemoryDesc();
        case CellType_Communicator:
            return CommunicatorDesc();
        case CellType_Void:
            return VoidDesc();
        default:
            return BaseDesc();
        }
    }

    SensorModeDesc createSensorModeDesc(SensorMode mode)
    {
        switch (mode) {
        case SensorMode_DetectEnergy:
            return DetectEnergyDesc();
        case SensorMode_DetectSolid:
            return DetectSolidDesc();
        case SensorMode_DetectFreeCell:
            return DetectFreeCellDesc();
        case SensorMode_DetectCreature:
            return DetectCreatureDesc();
        default:
            return DetectCreatureDesc();
        }
    }

    GeneratorModeDesc createGeneratorModeDesc(GeneratorMode mode)
    {
        switch (mode) {
        case GeneratorMode_SquareSignal:
            return SquareSignalDesc();
        case GeneratorMode_SawtoothSignal:
            return SawtoothSignalDesc();
        default:
            return SquareSignalDesc();
        }
    }

    AttackerModeDesc createAttackerModeDesc(AttackerMode mode)
    {
        switch (mode) {
        case AttackerMode_FreeCell:
            return AttackFreeCellDesc();
        case AttackerMode_Creature:
            return AttackCreatureDesc();
        default:
            return AttackCreatureDesc();
        }
    }

    MuscleModeDesc createMuscleModeDesc(MuscleMode mode)
    {
        switch (mode) {
        case MuscleMode_AutoBending:
            return AutoBendingDesc();
        case MuscleMode_ManualBending:
            return ManualBendingDesc();
        case MuscleMode_AngleBending:
            return AngleBendingDesc();
        case MuscleMode_AutoCrawling:
            return AutoCrawlingDesc();
        case MuscleMode_ManualCrawling:
            return ManualCrawlingDesc();
        case MuscleMode_DirectMovement:
            return DirectMovementDesc();
        default:
            return AutoBendingDesc();
        }
    }

    ReconnectorModeDesc createReconnectorModeDesc(ReconnectorMode mode)
    {
        switch (mode) {
        case ReconnectorMode_Solid:
            return ReconnectSolidDesc();
        case ReconnectorMode_FreeCell:
            return ReconnectFreeCellDesc();
        case ReconnectorMode_Creature:
            return ReconnectCreatureDesc();
        default:
            return ReconnectCreatureDesc();
        }
    }

    MemoryModeDesc createMemoryModeDesc(MemoryMode mode)
    {
        switch (mode) {
        case MemoryMode_SignalDelay:
            return SignalDelayDesc();
        case MemoryMode_SignalRecorder:
            return SignalRecorderDesc();
        case MemoryMode_SignalStorage:
            return SignalStorageDesc();
        case MemoryMode_SignalIntegrator:
            return SignalIntegratorDesc();
        default:
            return SignalDelayDesc();
        }
    }

    CommunicatorModeDesc createCommunicatorModeDesc(CommunicatorMode mode)
    {
        switch (mode) {
        case CommunicatorMode_Sender:
            return SenderDesc();
        case CommunicatorMode_Receiver:
            return ReceiverDesc();
        default:
            return SenderDesc();
        }
    }
}

_InspectionWindow::_InspectionWindow(uint64_t entityId, RealVector2D const& initialPos, bool creatureMode)
    : _entityId(entityId)
    , _initialPos(initialPos)
    , _creatureMode(creatureMode)
{
    _neuralNetWidget = _NeuralNetEditorWidget::create();
}

_InspectionWindow::~_InspectionWindow() {}

void _InspectionWindow::process()
{
    if (!_on) {
        return;
    }
    auto width = calcWindowWidth();
    float height;
    if (_creatureMode) {
        height = scale(295.0f);
    } else if (isExtendedObject()) {
        height = scale(500.0f);
    } else if (isSpawningPoint()) {
        height = scale(420.0f);
    } else {
        height = scale(180.0f);
    }
    auto borderlessRendering = _SimulationFacade::get()->getSimulationParameters().borderlessRendering.value;
    ImGui::SetNextWindowBgAlpha(Const::WindowAlpha * ImGui::GetStyle().Alpha);
    ImGui::SetNextWindowSize({width, height}, ImGuiCond_Appearing);
    ImGui::SetNextWindowPos({_initialPos.x, _initialPos.y}, ImGuiCond_Appearing);
    auto entity = EditorModel::get().getInspectedEntity(_entityId);
    if (ImGui::Begin(generateTitle().c_str(), &_on, ImGuiWindowFlags_HorizontalScrollbar)) {
        if (_isFirstFrame && _savedScrollY) {
            ImGui::SetScrollY(*_savedScrollY);
        }
        auto windowPos = ImGui::GetWindowPos();
        if (isExtendedObject()) {
            auto extendedObject = std::get<ExtendedObjectDesc>(entity);
            if (_creatureMode) {
                processCreature(extendedObject);
            } else {
                processObject(extendedObject);
            }
            EditorModel::get().addInspectedEntity(extendedObject);
        } else if (isSpawningPoint()) {
            processSpawningPoint(std::get<SpawningPointDesc>(entity));
        } else {
            processParticle(std::get<EnergyDesc>(entity));
        }
        _savedScrollY = ImGui::GetScrollY();
        _isFirstFrame = false;
        ImDrawList* drawList = ImGui::GetBackgroundDrawList();
        auto entityPos = Viewport::get().mapWorldToViewPosition(DescEditService::get().getPos(entity), borderlessRendering);
        auto factor = scale(1);

        drawList->AddLine({windowPos.x + 15.0f * factor, windowPos.y - 5.0f * factor}, {entityPos.x, entityPos.y}, Const::InspectorLineColor, 1.5f);
        drawList->AddRectFilled(
            {windowPos.x + 5.0f * factor, windowPos.y - 10.0f * factor}, {windowPos.x + 25.0f * factor, windowPos.y}, Const::InspectorRectColor, 1.0, 0);
        drawList->AddRect(
            {windowPos.x + 5.0f * factor, windowPos.y - 10.0f * factor}, {windowPos.x + 25.0f * factor, windowPos.y}, Const::InspectorLineColor, 1.0, 0, 2.0f);
    }
    ImGui::End();
}

bool _InspectionWindow::isClosed() const
{
    return !_on;
}

uint64_t _InspectionWindow::getId() const
{
    return _entityId;
}

RealVector2D _InspectionWindow::getInitialPos() const
{
    return _initialPos;
}

bool _InspectionWindow::isExtendedObject() const
{
    auto entity = EditorModel::get().getInspectedEntity(_entityId);
    return std::holds_alternative<ExtendedObjectDesc>(entity);
}

bool _InspectionWindow::isSpawningPoint() const
{
    auto entity = EditorModel::get().getInspectedEntity(_entityId);
    return std::holds_alternative<SpawningPointDesc>(entity);
}

std::string _InspectionWindow::generateTitle() const
{
    if (_creatureMode) {
        auto entity = EditorModel::get().getInspectedEntity(_entityId);
        auto const& creature = std::get<ExtendedObjectDesc>(entity).creature;
        return "Creature with id " + std::to_string(creature.has_value() ? creature->_id : _entityId);
    }
    if (isExtendedObject()) {
        return "Cell with id " + std::to_string(_entityId);
    }
    if (isSpawningPoint()) {
        return "Spawning point with id " + std::to_string(_entityId);
    }
    return "Energy particle with id " + std::to_string(_entityId);
}

void _InspectionWindow::processCreature(ExtendedObjectDesc& extendedObject)
{
    if (extendedObject.creature.has_value() && extendedObject.genome.has_value()) {
        auto origCreature = extendedObject.creature;
        processCreatureProperties(extendedObject);
        DescValidationService::get().validateAndCorrect(extendedObject);
        if (extendedObject.creature != origCreature) {
            _SimulationFacade::get()->changeCell(extendedObject);
        }
    }
}

void _InspectionWindow::processObject(ExtendedObjectDesc& extendedObject)
{
    auto& object = extendedObject.object;
    auto origObject = object;
    auto origCreature = extendedObject.creature;

    AlienGui::DynamicTableLayout table(TableColumnWidth);
    if (table.begin()) {
        processObjectNode(object);
        table.next();

        switch (object.getObjectType()) {
        case ObjectType_ElasticSolid:
            processElasticSolidNode(object);
            table.next();
            break;
        case ObjectType_RigidSolid:
            processRigidSolidNode(object);
            table.next();
            break;
        case ObjectType_Fluid:
            processFluidNode(object);
            table.next();
            break;
        case ObjectType_FreeCell:
            processFreeCellNode(object);
            table.next();
            break;
        case ObjectType_Cell: {
            processCellNode(object, extendedObject.genome);
            table.next();
            if (extendedObject.creature.has_value()) {
                processCreatureNode(extendedObject);
                table.next();
            }
            break;
        }
        default:
            break;
        }
        table.end();
    }

    DescValidationService::get().validateAndCorrect(extendedObject);

    applyPendingSignalEntries(extendedObject);
    if (object != origObject || extendedObject.creature != origCreature) {
        _SimulationFacade::get()->changeCell(extendedObject);
    }
}

void _InspectionWindow::applyPendingSignalEntries(ExtendedObjectDesc& extendedObject)
{
    if (!_pendingSignalEntries || extendedObject.object.getObjectType() != ObjectType_Cell) {
        return;
    }

    auto& cell = extendedObject.object.getCellRef();
    if (cell.getCellType() == CellType_Memory) {
        auto& memory = std::get<MemoryDesc>(cell._cellType);
        memory._signalEntries = *_pendingSignalEntries;
    }
    _pendingSignalEntries.reset();
}

void _InspectionWindow::processParticle(EnergyDesc particle)
{
    auto origParticle = particle;
    AlienGui::DynamicTableLayout table(TableColumnWidth);
    if (table.begin()) {
        if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Energy particle").rank(AlienGui::TreeNodeRank::High))) {
            processPropertiesSubNode("Energy particle", [&] {
                inspectorId("Particle id", particle._id, EntityAttribute::ParticleId);
                AlienGui::InputFloat2(
                    AlienGui::InputFloat2Parameters()
                        .name("Position")
                        .format("%.3f")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::Position)),
                    particle._pos.x,
                    particle._pos.y);
                AlienGui::InputFloat2(
                    AlienGui::InputFloat2Parameters()
                        .name("Velocity")
                        .format("%.3f")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::Velocity)),
                    particle._vel.x,
                    particle._vel.y);
                AlienGui::InputFloat(
                    AlienGui::InputFloatParameters().name("Energy").format("%.2f").textWidth(TextWidth).tooltip(
                        EntityAttributeHelp::get(EntityAttribute::ParticleEnergy)),
                    particle._energy);
                AlienGui::ComboColor(
                    AlienGui::ComboColorParameters()
                        .customizationColors(_SimulationFacade::get()->getSimulationParameters().customizationColors.value)
                        .name("Customization color")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::Color)),
                    particle._color);
            });
        }
        AlienGui::EndTreeNode();
        table.next();
        table.end();
    }
    if (particle != origParticle) {
        _SimulationFacade::get()->changeParticle(particle);
    }
}

void _InspectionWindow::processSpawningPoint(SpawningPointDesc spawningPoint)
{
    auto origSpawningPoint = spawningPoint;
    AlienGui::DynamicTableLayout table(TableColumnWidth);
    if (table.begin()) {
        processSpawningPointAppearanceNode(spawningPoint);
        processSpawningPointPropertiesNode(spawningPoint);
        processSpawningPointGenomesNode(spawningPoint);
        table.next();
        table.end();
    }
    if (spawningPoint != origSpawningPoint) {
        _SimulationFacade::get()->changeSpawningPoint(spawningPoint);
        EditorModel::get().addInspectedEntity(spawningPoint);
    }
}

void _InspectionWindow::processSpawningPointPropertiesNode(SpawningPointDesc& spawningPoint)
{
    processPropertiesSubNode("Spawning point", [&] {
        inspectorId("Spawning point id", spawningPoint._id, EntityAttribute::SpawningPointId);
        AlienGui::InputFloat2(
            AlienGui::InputFloat2Parameters()
                .name("Position")
                .format("%.2f")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointPosition)),
            spawningPoint._pos.x,
            spawningPoint._pos.y);
        AlienGui::InputFloat2(
            AlienGui::InputFloat2Parameters()
                .name("Velocity")
                .format("%.3f")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointVelocity)),
            spawningPoint._vel.x,
            spawningPoint._vel.y);
        AlienGui::ComboColor(
            AlienGui::ComboColorParameters()
                .customizationColors(_SimulationFacade::get()->getSimulationParameters().customizationColors.value)
                .name("Customization color")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointColor)),
            spawningPoint._color);
        AlienGui::ComboParameters modeParameters;
        modeParameters.name("Mode")
            .values(Const::SpawningPointModeStrings)
            .textWidth(TextWidth)
            .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointMode));
        AlienGui::Combo(modeParameters, spawningPoint._mode);
        AlienGui::Checkbox(
            AlienGui::CheckboxParameters().name("Separation").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointSeparation)),
            &spawningPoint._separation);
        AlienGui::InputInt(
            AlienGui::InputIntParameters()
                .name("Concatenations")
                .infinity(true)
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointNumConcatenations)),
            spawningPoint._numConcatenations);
        spawningPoint._numConcatenations = std::max(1, spawningPoint._numConcatenations);
        AlienGui::InputInt(
            AlienGui::InputIntParameters()
                .name("Spawn interval")
                .readOnly(!spawningPoint._separation)
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointInterval)),
            spawningPoint._interval);
        spawningPoint._interval = std::max(Const::SpawningPointInterval_Min, spawningPoint._interval);
        AlienGui::InputInt(
            AlienGui::InputIntParameters()
                .name("Build interval")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointAutoTriggerInterval)),
            spawningPoint._autoTriggerInterval);
        spawningPoint._autoTriggerInterval = std::max(Const::SpawningPointAutoTriggerInterval_Min, spawningPoint._autoTriggerInterval);
        if (spawningPoint._mode == SpawningPointMode_Collecting) {
            AlienGui::InputInt(
                AlienGui::InputIntParameters()
                    .name("Max genomes")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointMaxNumGenomes)),
                spawningPoint._maxNumGenomes);
            spawningPoint._maxNumGenomes = std::max(Const::SpawningPointMaxNumGenomes_Min, spawningPoint._maxNumGenomes);
            AlienGui::ColorCheckboxes(
                AlienGui::ColorCheckboxesParameters()
                    .customizationColors(_SimulationFacade::get()->getSimulationParameters().customizationColors.value)
                    .name("Color filter")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointRestrictToColors)),
                spawningPoint._restrictToColors);
        }
    });
}

void _InspectionWindow::processSpawningPointAppearanceNode(SpawningPointDesc& spawningPoint)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Appearance").rank(AlienGui::TreeNodeRank::Default).defaultOpen(true))) {
        AlienGui::InputFloat(
            AlienGui::InputFloatParameters().name("Radius").format("%.2f").step(0.25f).textWidth(TextWidth).tooltip(
                EntityAttributeHelp::get(EntityAttribute::SpawningPointRadius)),
            spawningPoint._radius);
        spawningPoint._radius = std::clamp(spawningPoint._radius, Const::SpawningPointRadius_Min, Const::SpawningPointRadius_Max);
    }
    AlienGui::EndTreeNode();
}

namespace
{
    int getLineageIdForGenome(std::vector<SpawningPointGenomeDesc> const& entries, GenomeDesc const& genome)
    {
        for (auto const& entry : entries) {
            if (_GenomeTabWidget::normalizeForEditor(entry._genome).equalWithoutId(genome)) {
                return entry._lineageId;
            }
        }
        return toInt(NumberGenerator::get().createLineageId());
    }

    SpawningPointGenomeDesc createSpawningPointGenomeFromEditor(std::vector<SpawningPointGenomeDesc> const& entries)
    {
        auto genome = GenomeEditorWindow::get().getCurrentGenome();
        auto lineageId = getLineageIdForGenome(entries, genome);
        genome._id = NumberGenerator::get().createEntityId();
        return SpawningPointGenomeDesc().genome(genome).lineageId(lineageId);
    }
}

void _InspectionWindow::processSpawningPointGenomesNode(SpawningPointDesc& spawningPoint)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Genomes").rank(AlienGui::TreeNodeRank::Default).defaultOpen(true))) {
        std::optional<int> removedIndex;
        if (ImGui::BeginTable("##SpawningPointGenomes", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
            ImGui::TableSetupColumn("Genome", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Lineage", ImGuiTableColumnFlags_WidthFixed, scale(70.0f));
            ImGui::TableSetupColumn("Generation", ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableHeadersRow();
            for (auto const& [index, entry] : spawningPoint._genomes | boost::adaptors::indexed(0)) {
                ImGui::PushID(toInt(index));
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                AlienGui::Text(entry._genome._name);
                ImGui::TableSetColumnIndex(1);
                AlienGui::Text(std::to_string(entry._lineageId));
                ImGui::TableSetColumnIndex(2);
                AlienGui::Text(AlienGui::TextParameters().text(std::to_string(entry._generation)).rightAligned(true));
                ImGui::TableSetColumnIndex(3);
                if (AlienGui::ActionButton(AlienGui::ActionButtonParameters().buttonText(ICON_FA_EDIT).tooltip("Open the genome in the genome editor"))) {
                    GenomeEditorWindow::get().openTab(entry._genome, false, true, entry._lineageId);
                }
                ImGui::SameLine();
                if (AlienGui::ActionButton(AlienGui::ActionButtonParameters().buttonText(ICON_FA_TRASH).tooltip("Remove the genome from the list"))) {
                    removedIndex = toInt(index);
                }
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
        if (removedIndex.has_value()) {
            spawningPoint._genomes.erase(spawningPoint._genomes.begin() + removedIndex.value());
        }

        auto isListFull = spawningPoint._mode == SpawningPointMode_Collecting && toInt(spawningPoint._genomes.size()) >= spawningPoint._maxNumGenomes;
        ImGui::BeginDisabled(isListFull);
        if (AlienGui::ActionButton(AlienGui::ActionButtonParameters()
                                       .buttonText(ICON_FA_PLUS "  Add current genome")
                                       .transparentBackground(false)
                                       .tooltip("Add the genome of the selected genome editor tab to the list"))) {
            spawningPoint._genomes.emplace_back(createSpawningPointGenomeFromEditor(spawningPoint._genomes));
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::BeginDisabled(spawningPoint._genomes.empty());
        if (AlienGui::ActionButton(AlienGui::ActionButtonParameters()
                                       .buttonText(ICON_FA_BROOM "  Clear")
                                       .transparentBackground(false)
                                       .tooltip("Remove all genomes from the list"))) {
            spawningPoint._genomes.clear();
        }
        ImGui::EndDisabled();
        AlienGui::HelpMarker(EntityAttributeHelp::get(EntityAttribute::SpawningPointGenomes));
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processObjectNode(ObjectDesc& object)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Object").rank(AlienGui::TreeNodeRank::High))) {
        processPropertiesSubNode("Object", [&] {
            inspectorId("Object id", object._id, EntityAttribute::ObjectId);
            if (object.getObjectType() == ObjectType_Cell && object.getCellRef()._constructor.has_value()
                && object.getCellRef()._constructor->_spawningPointId.has_value()) {
                inspectorId("Spawning point id", object.getCellRef()._constructor->_spawningPointId.value(), EntityAttribute::ObjectSpawningPointId);
            }
            AlienGui::InputFloat2(
                AlienGui::InputFloat2Parameters()
                    .name("Position")
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::Position)),
                object._pos.x,
                object._pos.y);
            AlienGui::InputFloat2(
                AlienGui::InputFloat2Parameters()
                    .name("Velocity")
                    .format("%.3f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::Velocity)),
                object._vel.x,
                object._vel.y);
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Stiffness")
                    .format("%.2f")
                    .step(0.05f)
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::Stiffness)),
                object._stiffness);
            AlienGui::ComboColor(
                AlienGui::ComboColorParameters()
                    .customizationColors(_SimulationFacade::get()->getSimulationParameters().customizationColors.value)
                    .name("Customization color")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::Color)),
                object._color);
            AlienGui::Checkbox(
                AlienGui::CheckboxParameters().name("Static").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::Static)),
                &object._isStatic);
            AlienGui::Checkbox(
                AlienGui::CheckboxParameters().name("Sticky").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::Sticky)), &object._sticky);

            auto objectType = object.getObjectType();
            AlienGui::ComboParameters typeParams;
            typeParams.name("Object type").textWidth(TextWidth).values(Const::ObjectTypeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::ObjectType));
            if (AlienGui::Combo(typeParams, objectType)) {
                object._type = createObjectTypeDesc(objectType);
            }
        });

        if (!object._connections.empty()) {
            if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Connections").rank(AlienGui::TreeNodeRank::Default))) {
                for (size_t i = 0; i < object._connections.size(); ++i) {
                    auto& conn = object._connections.at(i);
                    auto const connectionNumber = i + 1;
                    if (AlienGui::BeginTreeNode(
                            AlienGui::TreeNodeParameters().name("Connection #" + std::to_string(connectionNumber)).rank(AlienGui::TreeNodeRank::Low))) {
                        inspectorId("Connected id", conn._objectId, EntityAttribute::ConnectedId);
                        AlienGui::InputFloat(
                            AlienGui::InputFloatParameters()
                                .name("Distance")
                                .format("%.2f")
                                .textWidth(TextWidth)
                                .readOnly(true)
                                .tooltip(EntityAttributeHelp::get(EntityAttribute::ConnectionDistance)),
                            conn._distance);
                        AlienGui::InputFloat(
                            AlienGui::InputFloatParameters()
                                .name("Ref angle")
                                .format("%.2f")
                                .textWidth(TextWidth)
                                .readOnly(true)
                                .tooltip(EntityAttributeHelp::get(EntityAttribute::ConnectionRefAngle)),
                            conn._angleFromPrevious);
                    }
                    AlienGui::EndTreeNode();
                }
            }
            AlienGui::EndTreeNode();
        }
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processElasticSolidNode(ObjectDesc& object)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Elastic solid").rank(AlienGui::TreeNodeRank::High).defaultOpen(false))) {
        processPropertiesSubNode("ElasticSolid", [&] {
            auto& elasticSolid = object.getElasticSolidRef();
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters().name("Energy").format("%.2f").textWidth(TextWidth).tooltip(
                    EntityAttributeHelp::get(EntityAttribute::ElasticSolidEnergy)),
                elasticSolid._energy);
        });
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processRigidSolidNode(ObjectDesc& object)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Rigid solid").rank(AlienGui::TreeNodeRank::High).defaultOpen(false))) {
        processPropertiesSubNode("RigidSolid", [&] {
            auto& rigidSolid = object.getRigidSolidRef();
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters().name("Energy").format("%.2f").textWidth(TextWidth).tooltip(
                    EntityAttributeHelp::get(EntityAttribute::RigidSolidEnergy)),
                rigidSolid._energy);
        });
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processFluidNode(ObjectDesc& object)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Fluid").rank(AlienGui::TreeNodeRank::High).defaultOpen(false))) {
        processPropertiesSubNode("Fluid", [&] {
            auto& fluid = object.getFluidRef();
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters().name("Energy").format("%.2f").textWidth(TextWidth).tooltip(
                    EntityAttributeHelp::get(EntityAttribute::FluidEnergy)),
                fluid._energy);
            AlienGui::SliderFloat(
                AlienGui::SliderFloatParameters().name("Glow").min(0.0f).max(1.0f).format("%.2f").textWidth(TextWidth).tooltip(
                    EntityAttributeHelp::get(EntityAttribute::FluidGlow)),
                &fluid._glow);
        });
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processFreeCellNode(ObjectDesc& object)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Free cell").rank(AlienGui::TreeNodeRank::High).defaultOpen(false))) {
        processPropertiesSubNode("Free cell", [&] {
            auto& freeCell = object.getFreeCellRef();
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters().name("Energy").format("%.2f").textWidth(TextWidth).tooltip(
                    EntityAttributeHelp::get(EntityAttribute::FreeCellEnergy)),
                freeCell._energy);
            AlienGui::InputInt(
                AlienGui::InputIntParameters().name("Age").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::FreeCellAge)), freeCell._age);
        });
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processCellNode(ObjectDesc& object, std::optional<GenomeDesc> const& genome)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Cell").rank(AlienGui::TreeNodeRank::High).defaultOpen(false))) {
        auto& cell = object.getCellRef();
        processPropertiesSubNode("Cell", [&] {
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Usable energy")
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CellUsableEnergy)),
                cell._usableEnergy);
            auto rawEnergy = cell.getRawEnergy();
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Raw energy")
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .readOnly(true)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CellRawEnergy)),
                rawEnergy);
            AlienGui::InputOptionalFloat(
                AlienGui::InputFloatParameters()
                    .name("Front angle")
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CellFrontAngle)),
                cell._frontAngle);
            AlienGui::InputInt(
                AlienGui::InputIntParameters().name("Age").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::CellAge)), cell._age);
            static std::vector<std::string> const cellStateStrings = {"Ready", "Under construction", "Being activated", "Dying", "Instant dying"};
            AlienGui::ComboParameters stateParams;
            stateParams.name("Cell state").textWidth(TextWidth).values(cellStateStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::CellState));
            AlienGui::Combo(stateParams, cell._cellState);
            AlienGui::InputInt(
                AlienGui::InputIntParameters().name("Node index").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::CellNodeIndex)),
                cell._nodeIndex);
            AlienGui::InputInt(
                AlienGui::InputIntParameters().name("Gene index").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::CellGeneIndex)),
                cell._geneIndex);
            AlienGui::InputInt(
                AlienGui::InputIntParameters()
                    .name("Concatenation index")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CellConcatenationIndex)),
                cell._concatenationIndex);
            AlienGui::InputInt(
                AlienGui::InputIntParameters().name("Branch index").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::CellBranchIndex)),
                cell._branchIndex);
            AlienGui::InputInt(
                AlienGui::InputIntParameters()
                    .name("Construction id")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CellConstructionId)),
                cell._constructionId);
            AlienGui::InputInt(
                AlienGui::InputIntParameters()
                    .name("Activation time")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CellActivationTime)),
                cell._activationTime);
            AlienGui::Checkbox(
                AlienGui::CheckboxParameters().name("Head cell").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::CellHeadCell)),
                &cell._headCell);

            auto cellType = cell.getCellType();
            AlienGui::ComboParameters cellTypeParams;
            cellTypeParams.name("Cell type").textWidth(TextWidth).values(Const::CellTypeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::CellType));
            if (AlienGui::Combo(cellTypeParams, cellType)) {
                cell._cellType = createCellTypeDesc(cellType);
                if (cellType == CellType_Void) {
                    cell._constructor = std::nullopt;
                }
            }

            // Void cells cannot have a constructor
            if (cellType != CellType_Void) {
                bool hasConstructor = cell._constructor.has_value();
                AlienGui::Checkbox(
                    AlienGui::CheckboxParameters()
                        .name("Has constructor")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::CellHasConstructor)),
                    &hasConstructor);
                if (hasConstructor && !cell._constructor.has_value()) {
                    cell._constructor = ConstructorDesc();
                } else if (!hasConstructor && cell._constructor.has_value()) {
                    cell._constructor = std::nullopt;
                }
            }
        });

        processRawEnergyNode(cell);

        processCellTypeNode(cell, genome);

        if (cell.getCellType() != CellType_Void && cell._constructor.has_value()) {
            processConstructorNode(cell._constructor.value(), genome);
        }

        processNeuralActivityNode(cell);
        if (cell.getCellType() != CellType_Void) {
            processNeuralNetNode(object);
        }
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processRawEnergyNode(CellDesc& cell)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Raw energy by color").rank(AlienGui::TreeNodeRank::Default).defaultOpen(false))) {
        auto const& customizationColors = _SimulationFacade::get()->getSimulationParameters().customizationColors.value;
        for (auto const& [index, rawEnergy] : cell._rawEnergies | boost::adaptors::indexed(0)) {
            auto color = toInt(index);
            ImGui::PushID(color);
            AlienGui::ColorField(customizationColors[color].toRgbColor());
            ImGui::SameLine();
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Color #" + std::to_string(color))
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CellRawEnergyOfColor)),
                rawEnergy);
            ImGui::PopID();
        }
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processConstructorNode(ConstructorDesc& constructor, std::optional<GenomeDesc> const& genome)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Constructor").rank(AlienGui::TreeNodeRank::Default).defaultOpen(false))) {
        AlienGui::InputOptionalInt(
            AlienGui::InputIntParameters()
                .name("Auto trigger interval")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::ConstructorAutoTriggerInterval)),
            constructor._autoTriggerInterval);
        AlienGui::InputFloat(
            AlienGui::InputFloatParameters()
                .name("Construction angle")
                .format("%.2f")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::ConstructorConstructionAngle)),
            constructor._constructionAngle);
        int providedEnergy = constructor._provideEnergy;
        if (AlienGui::Combo(
                AlienGui::ComboParameters()
                    .name("Provide energy")
                    .textWidth(TextWidth)
                    .values(Const::ProvideEnergyStrings)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::ConstructorProvideEnergy)),
                providedEnergy)) {
            constructor._provideEnergy = static_cast<ProvideEnergy>(providedEnergy);
        }
        AlienGui::InputFloat(
            AlienGui::InputFloatParameters()
                .name("Reserved energy")
                .format("%.2f")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::ConstructorReservedEnergy)),
            constructor._reservedEnergy);
        AlienGui::Checkbox(
            AlienGui::CheckboxParameters().name("Separation").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::ConstructorSeparation)),
            &constructor._separation);
        auto numBranches = constructor._numBranches - 1;
        if (constructor._separation) {
            ImGui::BeginDisabled();
        }
        AlienGui::Switcher(
            AlienGui::SwitcherParameters()
                .name("Number of branches")
                .values({"1", "2", "3", "4", "5", "6"})
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::ConstructorNumBranches)),
            &numBranches);
        if (constructor._separation) {
            ImGui::EndDisabled();
        }
        constructor._numBranches = numBranches + 1;
        AlienGui::InputInt(
            AlienGui::InputIntParameters()
                .name("Concatenations")
                .infinity(true)
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::ConstructorNumConcatenations)),
            constructor._numConcatenations);
        geneIndexWidget(genome, constructor._geneIndex, EntityAttribute::ConstructorGeneIndex);
    }
    AlienGui::EndTreeNode();
}


void _InspectionWindow::processCreatureProperties(ExtendedObjectDesc& extendedObject)
{
    auto& creature = extendedObject.creature.value();
    inspectorId("Creature id", creature._id, EntityAttribute::CreatureId);
    inspectorText("Generation", std::to_string(creature._generation), EntityAttribute::CreatureGeneration);
    inspectorText("Num cells", std::to_string(creature._numCells), EntityAttribute::CreatureNumCells);
    AlienGui::InputInt(
        AlienGui::InputIntParameters().name("Lineage id").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::CreatureLineageId)),
        creature._lineageId);
    inspectorText("Mutations (in lineage)", std::to_string(creature._accumulatedMutationsInLineage), EntityAttribute::CreatureMutationsInLineage);
    inspectorText("Mutations (total)", std::to_string(creature._accumulatedMutations), EntityAttribute::CreatureMutationsTotal);
    auto& genome = extendedObject.genome.value();
    inspectorText("Genome name", genome._name, EntityAttribute::CreatureGenomeName);
    inspectorText("Resistance to injection", genome._resistanceToInjection ? "Yes" : "No", EntityAttribute::CreatureResistanceToInjection);
    inspectorText("Apply meta-mutations", genome._applyMetaMutations ? "Yes" : "No", EntityAttribute::CreatureApplyMetaMutations);
    if (AlienGui::Button(AlienGui::ButtonParameters()
                             .buttonText("Edit")
                             .name("Edit genome")
                             .textWidth(TextWidth)
                             .tooltip(EntityAttributeHelp::get(EntityAttribute::CreatureEditGenome)))) {
        GenomeEditorWindow::get().openTab(genome, false, true, creature._lineageId);
    }
}

void _InspectionWindow::processCreatureNode(ExtendedObjectDesc& extendedObject)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Creature").rank(AlienGui::TreeNodeRank::High).defaultOpen(false))) {
        processPropertiesSubNode("Creature", [&] { processCreatureProperties(extendedObject); });
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processNeuralActivityNode(CellDesc& cell)
{
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name("Neural activity").rank(AlienGui::TreeNodeRank::Default).defaultOpen(false))) {
        auto& signals = cell._neuralActivity._signals;
        if (static_cast<int>(signals.size()) < STANDARD_NEURONS_PER_CELL) {
            signals.resize(STANDARD_NEURONS_PER_CELL, 0.0f);
        }
        for (auto index : std::views::iota(0, STANDARD_NEURONS_PER_CELL)) {
            AlienGui::SliderFloat(
                AlienGui::SliderFloatParameters()
                    .name("Signal #" + std::to_string(index))
                    .min(-2.0f)
                    .max(2.0f)
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::NeuralSignal)),
                &signals.at(index));
        }

        auto& memory = cell._neuralActivity._memory;
        if (static_cast<int>(memory.size()) < MEMORY_NEURONS_PER_CELL) {
            memory.resize(MEMORY_NEURONS_PER_CELL, 0.0f);
        }
        for (auto index : std::views::iota(0, MEMORY_NEURONS_PER_CELL)) {
            AlienGui::SliderFloat(
                AlienGui::SliderFloatParameters()
                    .name("Mem #" + std::to_string(index))
                    .min(-2.0f)
                    .max(2.0f)
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::NeuralMemory)),
                &memory.at(index));
        }
    }
    AlienGui::EndTreeNode();
}

void _InspectionWindow::processNeuralNetNode(ObjectDesc& object)
{
    auto expandButtonClicked = false;
    if (AlienGui::BeginTreeNode(
            AlienGui::TreeNodeParameters().name("Neural network").rank(AlienGui::TreeNodeRank::Default).defaultOpen(false), &expandButtonClicked)) {
        auto& cell = object.getCellRef();
        _NeuralNetEditorWidget::LiveData liveData;
        liveData.memory = cell._neuralActivity._memory;
        liveData.energy = cell._usableEnergy;
        liveData.attacked = cell._event == CellEvent_Attacked && cell._eventCounter > 0;
        liveData.age = cell._age;
        liveData.speed = Math::length(object._vel);
        _neuralNetWidget->process(
            cell._neuralNetwork._weights,
            cell._neuralNetwork._biases,
            cell._neuralNetwork._activationFunctions,
            cell._neuralNetwork._connectionWeights,
            CellFunctionChannels::getModules(cell),
            liveData,
            _NeuralNetEditorWidget::HeightMode::Natural);
    }
    AlienGui::EndTreeNode();

    if (expandButtonClicked) {
        _neuralNetWidget->openDialog();
    }
}

namespace
{
    void processMemoryChannelBits(uint16_t& bitMask)
    {
        bool bits[STANDARD_NEURONS_PER_CELL];
        for (int i = 0; i < STANDARD_NEURONS_PER_CELL; ++i) {
            bits[i] = (bitMask & (1 << i)) != 0;
        }
        AlienGui::MultiCheckboxes(
            AlienGui::MultiCheckboxesParameters()
                .name("Channel mask bit 0-3")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::MemoryChannelMask)),
            bits[0],
            bits[1],
            bits[2],
            bits[3]);
        AlienGui::MultiCheckboxes(
            AlienGui::MultiCheckboxesParameters()
                .name("Channel mask bit 4-7")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::MemoryChannelMask)),
            bits[4],
            bits[5],
            bits[6],
            bits[7]);
        bitMask = 0;
        for (int i = 0; i < STANDARD_NEURONS_PER_CELL; ++i) {
            if (bits[i]) {
                bitMask |= 1 << i;
            }
        }
    }
}

void _InspectionWindow::processCellTypeNode(CellDesc& cell, std::optional<GenomeDesc> const& genome)
{
    auto cellType = cell.getCellType();
    auto const& cellTypeName = Const::CellTypeStrings.at(cellType);
    if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters().name(cellTypeName + "##Cell node").rank(AlienGui::TreeNodeRank::Default).defaultOpen(false))) {
        auto const& customizationColors = _SimulationFacade::get()->getSimulationParameters().customizationColors.value;

        if (cellType == CellType_Depot) {
            auto& depot = std::get<DepotDesc>(cell._cellType);
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Storage limit")
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::DepotStorageLimit)),
                depot._storageLimit);
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Stored usable energy")
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::DepotStoredEnergy)),
                depot._storedUsableEnergy);
        } else if (cellType == CellType_Sensor) {
            auto& sensor = std::get<SensorDesc>(cell._cellType);
            AlienGui::Checkbox(
                AlienGui::CheckboxParameters().name("Auto trigger").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::SensorAutoTrigger)),
                &sensor._autoTrigger);
            AlienGui::Checkbox(
                AlienGui::CheckboxParameters()
                    .name("Tag for attackers")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorTagForAttackers)),
                &sensor._tagForAttackers);
            auto mode = sensor.getMode();
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode").textWidth(TextWidth).values(Const::SensorModeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::SensorMode));
            if (AlienGui::Combo(modeParams, mode)) {
                sensor._mode = createSensorModeDesc(mode);
            }
            if (mode == SensorMode_DetectEnergy) {
                auto& m = std::get<DetectEnergyDesc>(sensor._mode);
                AlienGui::InputFloat(
                    AlienGui::InputFloatParameters()
                        .name("Min density")
                        .step(0.05f)
                        .format("%.2f")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorEnergyMinDensity)),
                    m._minDensity);
            } else if (mode == SensorMode_DetectFreeCell) {
                auto& m = std::get<DetectFreeCellDesc>(sensor._mode);
                AlienGui::InputFloat(
                    AlienGui::InputFloatParameters()
                        .name("Min density")
                        .step(0.05f)
                        .format("%.2f")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorFreeCellMinDensity)),
                    m._minDensity);
                AlienGui::ColorCheckboxes(
                    AlienGui::ColorCheckboxesParameters()
                        .customizationColors(customizationColors)
                        .name("Restrict to colors")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorRestrictToColors)),
                    m._restrictToColors);
            } else if (mode == SensorMode_DetectCreature) {
                auto& m = std::get<DetectCreatureDesc>(sensor._mode);
                AlienGui::InputOptionalInt(
                    AlienGui::InputIntParameters()
                        .name("Min num cells")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorMinNumCells)),
                    m._minNumCells);
                AlienGui::InputOptionalInt(
                    AlienGui::InputIntParameters()
                        .name("Max num cells")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorMaxNumCells)),
                    m._maxNumCells);
                AlienGui::ColorCheckboxes(
                    AlienGui::ColorCheckboxesParameters()
                        .customizationColors(customizationColors)
                        .name("Restrict to colors")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorRestrictToColors)),
                    m._restrictToColors);
                AlienGui::ComboParameters lineageParams;
                lineageParams.name("Restrict to lineage")
                    .textWidth(TextWidth)
                    .values({"No", "Same lineage", "Other lineage"})
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorRestrictToLineage));
                AlienGui::Combo(lineageParams, m._restrictToLineage);
            }
            AlienGui::SliderInt(
                AlienGui::SliderIntParameters()
                    .name("Min range")
                    .min(Const::SensorRange_Min)
                    .max(Const::SensorRange_Max)
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorMinRange)),
                &sensor._minRange);
            AlienGui::SliderInt(
                AlienGui::SliderIntParameters()
                    .name("Max range")
                    .min(Const::SensorRange_Min)
                    .max(Const::SensorRange_Max)
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::SensorMaxRange)),
                &sensor._maxRange);
        } else if (cellType == CellType_Generator) {
            auto& generator = std::get<GeneratorDesc>(cell._cellType);
            AlienGui::Checkbox(
                AlienGui::CheckboxParameters().name("Additive").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::GeneratorAdditive)),
                &generator._additive);
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Min value")
                    .step(0.05f)
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::GeneratorMinValue)),
                generator._minValue);
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Max value")
                    .step(0.05f)
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::GeneratorMaxValue)),
                generator._maxValue);
            AlienGui::InputInt(
                AlienGui::InputIntParameters().name("Time offset").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::GeneratorTimeOffset)),
                generator._timeOffset);
            auto mode = generator.getMode();
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode").textWidth(TextWidth).values(Const::GeneratorModeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::GeneratorMode));
            if (AlienGui::Combo(modeParams, mode)) {
                generator._mode = createGeneratorModeDesc(mode);
            }
            if (mode == GeneratorMode_SquareSignal) {
                auto& m = std::get<SquareSignalDesc>(generator._mode);
                AlienGui::InputInt(
                    AlienGui::InputIntParameters().name("Period").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::GeneratorPeriod)),
                    m._period);
            } else if (mode == GeneratorMode_SawtoothSignal) {
                auto& m = std::get<SawtoothSignalDesc>(generator._mode);
                AlienGui::InputInt(
                    AlienGui::InputIntParameters().name("Period").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::GeneratorPeriod)),
                    m._period);
            }
        } else if (cellType == CellType_Attacker) {
            auto& attacker = std::get<AttackerDesc>(cell._cellType);
            auto mode = attacker.getMode();
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode").textWidth(TextWidth).values(Const::AttackerModeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::AttackerMode));
            if (AlienGui::Combo(modeParams, mode)) {
                attacker._mode = createAttackerModeDesc(mode);
            }
            if (mode == AttackerMode_FreeCell) {
                auto& m = std::get<AttackFreeCellDesc>(attacker._mode);
                AlienGui::ColorCheckboxes(
                    AlienGui::ColorCheckboxesParameters()
                        .customizationColors(customizationColors)
                        .name("Restrict to colors")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::AttackerRestrictToColors)),
                    m._restrictToColors);
            }
        } else if (cellType == CellType_Injector) {
            auto& injector = std::get<InjectorDesc>(cell._cellType);
            geneIndexWidget(genome, injector._geneIndex, EntityAttribute::InjectorGeneIndex);
        } else if (cellType == CellType_Muscle) {
            auto& muscle = std::get<MuscleDesc>(cell._cellType);
            auto mode = muscle.getMode();
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode").textWidth(TextWidth).values(Const::MuscleModeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::MuscleMode));
            if (AlienGui::Combo(modeParams, mode)) {
                muscle._mode = createMuscleModeDesc(mode);
            }
            auto maxAngleDeviationParams = AlienGui::SliderFloatParameters()
                                               .name("Max angle deviation")
                                               .min(0.0f)
                                               .max(1.0f)
                                               .format("%.2f")
                                               .textWidth(TextWidth)
                                               .tooltip(EntityAttributeHelp::get(EntityAttribute::MuscleMaxAngleDeviation));
            auto maxDistanceDeviationParams = AlienGui::SliderFloatParameters()
                                                  .name("Max distance deviation")
                                                  .min(0.0f)
                                                  .max(1.0f)
                                                  .format("%.2f")
                                                  .textWidth(TextWidth)
                                                  .tooltip(EntityAttributeHelp::get(EntityAttribute::MuscleMaxDistanceDeviation));
            auto forwardBackwardRatioParams = AlienGui::SliderFloatParameters()
                                                  .name("Forward backward ratio")
                                                  .min(0.0f)
                                                  .max(1.0f)
                                                  .format("%.2f")
                                                  .textWidth(TextWidth)
                                                  .tooltip(EntityAttributeHelp::get(EntityAttribute::MuscleForwardBackwardRatio));
            if (mode == MuscleMode_AutoBending) {
                auto& m = std::get<AutoBendingDesc>(muscle._mode);
                AlienGui::SliderFloat(maxAngleDeviationParams, &m._maxAngleDeviation);
                AlienGui::SliderFloat(forwardBackwardRatioParams, &m._forwardBackwardRatio);
            } else if (mode == MuscleMode_ManualBending) {
                auto& m = std::get<ManualBendingDesc>(muscle._mode);
                AlienGui::SliderFloat(maxAngleDeviationParams, &m._maxAngleDeviation);
                AlienGui::SliderFloat(forwardBackwardRatioParams, &m._forwardBackwardRatio);
            } else if (mode == MuscleMode_AngleBending) {
                auto& m = std::get<AngleBendingDesc>(muscle._mode);
                AlienGui::SliderFloat(maxAngleDeviationParams, &m._maxAngleDeviation);
                AlienGui::InputFloat(
                    AlienGui::InputFloatParameters()
                        .name("Attraction repulsion ratio")
                        .step(0.05f)
                        .format("%.2f")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::MuscleAttractionRepulsionRatio)),
                    m._attractionRepulsionRatio);
            } else if (mode == MuscleMode_AutoCrawling) {
                auto& m = std::get<AutoCrawlingDesc>(muscle._mode);
                AlienGui::SliderFloat(maxDistanceDeviationParams, &m._maxDistanceDeviation);
                AlienGui::SliderFloat(forwardBackwardRatioParams, &m._forwardBackwardRatio);
            } else if (mode == MuscleMode_ManualCrawling) {
                auto& m = std::get<ManualCrawlingDesc>(muscle._mode);
                AlienGui::SliderFloat(maxDistanceDeviationParams, &m._maxDistanceDeviation);
                AlienGui::SliderFloat(forwardBackwardRatioParams, &m._forwardBackwardRatio);
            }
        } else if (cellType == CellType_Defender) {
            auto& defender = std::get<DefenderDesc>(cell._cellType);
            int defMode = defender._mode;
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode").textWidth(TextWidth).values(Const::DefenderModeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::DefenderMode));
            if (AlienGui::Combo(modeParams, defMode)) {
                defender._mode = static_cast<DefenderMode>(defMode);
            }
        } else if (cellType == CellType_Reconnector) {
            auto& reconnector = std::get<ReconnectorDesc>(cell._cellType);
            auto mode = reconnector.getMode();
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode")
                .textWidth(TextWidth)
                .values(Const::ReconnectorModeStrings)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::ReconnectorMode));
            if (AlienGui::Combo(modeParams, mode)) {
                reconnector._mode = createReconnectorModeDesc(mode);
            }
            if (mode == ReconnectorMode_FreeCell) {
                auto& m = std::get<ReconnectFreeCellDesc>(reconnector._mode);
                AlienGui::ColorCheckboxes(
                    AlienGui::ColorCheckboxesParameters()
                        .customizationColors(customizationColors)
                        .name("Restrict to colors")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::ReconnectorRestrictToColors)),
                    m._restrictToColors);
            } else if (mode == ReconnectorMode_Creature) {
                auto& m = std::get<ReconnectCreatureDesc>(reconnector._mode);
                AlienGui::InputOptionalInt(
                    AlienGui::InputIntParameters()
                        .name("Min num cells")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::ReconnectorMinNumCells)),
                    m._minNumCells);
                AlienGui::InputOptionalInt(
                    AlienGui::InputIntParameters()
                        .name("Max num cells")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::ReconnectorMaxNumCells)),
                    m._maxNumCells);
                AlienGui::ColorCheckboxes(
                    AlienGui::ColorCheckboxesParameters()
                        .customizationColors(customizationColors)
                        .name("Restrict to colors")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::ReconnectorRestrictToColors)),
                    m._restrictToColors);
                AlienGui::ComboParameters lineageParams;
                lineageParams.name("Restrict to lineage")
                    .textWidth(TextWidth)
                    .values({"No", "Same lineage", "Other lineage"})
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::ReconnectorRestrictToLineage));
                AlienGui::Combo(lineageParams, m._restrictToLineage);
            }
        } else if (cellType == CellType_Detonator) {
            auto& detonator = std::get<DetonatorDesc>(cell._cellType);
            static std::vector<std::string> const detonatorStateStrings = {"Ready", "Activated", "Exploded"};
            int state = detonator._state;
            AlienGui::ComboParameters stateParams;
            stateParams.name("State").textWidth(TextWidth).values(detonatorStateStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::DetonatorState));
            if (AlienGui::Combo(stateParams, state)) {
                detonator._state = static_cast<DetonatorState>(state);
            }
            AlienGui::InputInt(
                AlienGui::InputIntParameters().name("Countdown").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::DetonatorCountdown)),
                detonator._countdown);
        } else if (cellType == CellType_Digestor) {
            auto& digestor = std::get<DigestorDesc>(cell._cellType);
            AlienGui::SliderFloat(
                AlienGui::SliderFloatParameters()
                    .name("Energy conductivity")
                    .max(1.0f)
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::DigestorEnergyConductivity)),
                &digestor._rawEnergyConductivity);
            auto conversion = digestor.getRawEnergyConversionRate();
            AlienGui::SliderFloat(
                AlienGui::SliderFloatParameters()
                    .name("Energy conversion")
                    .max(1.0f)
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::DigestorEnergyConversion)),
                &conversion);
            digestor.setRawEnergyConversionRate(conversion);
            AlienGui::InputFloat(
                AlienGui::InputFloatParameters()
                    .name("Byproduct energy")
                    .format("%.2f")
                    .textWidth(TextWidth)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::DigestorByproductEnergy)),
                digestor._byproductEnergy);
            AlienGui::ComboColor(
                AlienGui::ComboColorParameters()
                    .name("Byproduct color")
                    .textWidth(TextWidth)
                    .customizationColors(_SimulationFacade::get()->getSimulationParameters().customizationColors.value)
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::DigestorByproductColor)),
                digestor._byproductColor);
        } else if (cellType == CellType_Memory) {
            auto& memory = std::get<MemoryDesc>(cell._cellType);
            auto mode = memory.getMode();
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode").textWidth(TextWidth).values(Const::MemoryModeStrings).tooltip(EntityAttributeHelp::get(EntityAttribute::MemoryMode));
            if (AlienGui::Combo(modeParams, mode)) {
                memory._mode = createMemoryModeDesc(mode);
                if (mode == MemoryMode_SignalRecorder || mode == MemoryMode_SignalStorage) {
                    memory._signalEntries.resize(8, SignalEntryDesc());
                }
            }
            if (mode == MemoryMode_SignalDelay) {
                auto& m = std::get<SignalDelayDesc>(memory._mode);
                AlienGui::InputInt(
                    AlienGui::InputIntParameters().name("Delay").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::MemoryDelay)),
                    m._delay);
            } else if (mode == MemoryMode_SignalRecorder) {
                auto& m = std::get<SignalRecorderDesc>(memory._mode);
                AlienGui::Checkbox(
                    AlienGui::CheckboxParameters().name("Read only").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::MemoryReadOnly)),
                    &m._readOnly);
            } else if (mode == MemoryMode_SignalStorage) {
                auto& m = std::get<SignalStorageDesc>(memory._mode);
                AlienGui::Checkbox(
                    AlienGui::CheckboxParameters().name("Read only").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::MemoryReadOnly)),
                    &m._readOnly);
            } else if (mode == MemoryMode_SignalIntegrator) {
                auto& m = std::get<SignalIntegratorDesc>(memory._mode);
                AlienGui::SliderFloat(
                    AlienGui::SliderFloatParameters()
                        .name("New signal weight")
                        .max(1.0f)
                        .format("%.2f")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::MemoryNewSignalWeight)),
                    &m._newSignalWeight);
            }
            processMemoryChannelBits(memory._channelBitMask);
            if (AlienGui::Button(AlienGui::ButtonParameters()
                                     .buttonText("Edit")
                                     .name("Signal buffer")
                                     .textWidth(TextWidth)
                                     .tooltip(EntityAttributeHelp::get(EntityAttribute::MemorySignalBuffer)))) {
                SignalsBufferDialog::get().open(
                    memory._signalEntries, [this](std::vector<SignalEntryDesc> const& entries) { _pendingSignalEntries = entries; });
            }
        } else if (cellType == CellType_Communicator) {
            auto& communicator = std::get<CommunicatorDesc>(cell._cellType);
            auto mode = communicator.getMode();
            AlienGui::ComboParameters modeParams;
            modeParams.name("Mode")
                .textWidth(TextWidth)
                .values(Const::CommunicatorModeStrings)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::CommunicatorMode));
            if (AlienGui::Combo(modeParams, mode)) {
                communicator._mode = createCommunicatorModeDesc(mode);
            }
            if (mode == CommunicatorMode_Sender) {
                auto& m = std::get<SenderDesc>(communicator._mode);
                AlienGui::SliderInt(
                    AlienGui::SliderIntParameters().name("Range").min(0).max(20).textWidth(TextWidth).tooltip(
                        EntityAttributeHelp::get(EntityAttribute::CommunicatorRange)),
                    &m._range);
                AlienGui::Checkbox(
                    AlienGui::CheckboxParameters().name("One-way").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::CommunicatorOneway)),
                    &m._oneway);
            } else if (mode == CommunicatorMode_Receiver) {
                auto& m = std::get<ReceiverDesc>(communicator._mode);
                AlienGui::ColorCheckboxes(
                    AlienGui::ColorCheckboxesParameters()
                        .customizationColors(customizationColors)
                        .name("Restrict to colors")
                        .textWidth(TextWidth)
                        .tooltip(EntityAttributeHelp::get(EntityAttribute::CommunicatorRestrictToColors)),
                    m._restrictToColors);
                AlienGui::ComboParameters lineageParams;
                lineageParams.name("Restrict to lineage")
                    .textWidth(TextWidth)
                    .values({"No", "Same lineage", "Other lineage"})
                    .tooltip(EntityAttributeHelp::get(EntityAttribute::CommunicatorRestrictToLineage));
                AlienGui::Combo(lineageParams, m._restrictToLineage);
            }
        }
    }
    AlienGui::EndTreeNode();
}

float _InspectionWindow::calcWindowWidth() const
{
    if (_creatureMode) {
        return StyleService::get().scale(CreatureWindowWidth);
    }
    if (isExtendedObject() || isSpawningPoint()) {
        return StyleService::get().scale(CellWindowWidth);
    }
    return StyleService::get().scale(ParticleWindowWidth);
}
