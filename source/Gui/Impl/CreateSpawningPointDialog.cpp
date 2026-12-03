#include "CreateSpawningPointDialog.h"

#include <imgui.h>

#include <Base/NumberGenerator.h>

#include <Data/Descs.h>

#include <Engine/Interface/SimulationFacade.h>

#include "AlienGui.h"
#include "EditorModel.h"
#include "EntityAttributeHelp.h"
#include "OverlayController.h"
#include "StyleService.h"
#include "Viewport.h"

namespace
{
    auto constexpr TextWidth = 140.0f;
}

void CreateSpawningPointDialog::open(GenomeDesc const& genome)
{
    _genome = genome;
    AlienDialog::open();
}

CreateSpawningPointDialog::CreateSpawningPointDialog()
    : AlienDialog("Create spawning point", {460.0f, 280.0f})
{}

void CreateSpawningPointDialog::processIntern()
{
    AlienGui::Group(AlienGui::GroupParameters().text("Spawning point for " + _genome._name));

    AlienGui::SwitcherParameters modeParameters;
    modeParameters.name("Mode")
        .values(Const::SpawningPointModeStrings)
        .textWidth(TextWidth)
        .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointMode));
    AlienGui::Switcher(modeParameters, &_mode);

    AlienGui::InputInt(
        AlienGui::InputIntParameters().name("Interval").textWidth(TextWidth).tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointInterval)),
        _interval);
    _interval = std::max(Const::SpawningPointInterval_Min, _interval);

    if (_mode == SpawningPointMode_Collecting) {
        AlienGui::InputInt(
            AlienGui::InputIntParameters()
                .name("Max genomes")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointMaxNumGenomes)),
            _maxNumGenomes);
        _maxNumGenomes = std::clamp(_maxNumGenomes, Const::SpawningPointMaxNumGenomes_Min, Const::SpawningPointMaxNumGenomes_Max);
        AlienGui::ColorCheckboxes(
            AlienGui::ColorCheckboxesParameters()
                .customizationColors(_SimulationFacade::get()->getSimulationParameters().customizationColors.value)
                .name("Color filter")
                .textWidth(TextWidth)
                .tooltip(EntityAttributeHelp::get(EntityAttribute::SpawningPointRestrictToColors)),
            _restrictToColors);
    }

    ImGui::Dummy({0, ImGui::GetContentRegionAvail().y - scale(50.0f)});
    AlienGui::Separator();

    if (AlienGui::Button("OK")) {
        onCreateSpawningPoint();
        close();
    }
    ImGui::SetItemDefaultFocus();
    ImGui::SameLine();
    if (AlienGui::Button("Cancel")) {
        close();
    }
}

void CreateSpawningPointDialog::onCreateSpawningPoint()
{
    auto genome = _genome;
    genome._id = NumberGenerator::get().createEntityId();

    ContentDesc content;
    content._spawningPoints.emplace_back(SpawningPointDesc()
                                             .pos(Viewport::get().getCenterInWorldPos())
                                             .mode(_mode)
                                             .interval(_interval)
                                             .maxNumGenomes(_maxNumGenomes)
                                             .restrictToColors(_restrictToColors)
                                             .genomes({SpawningPointGenomeDesc().genome(genome).lineageId(toInt(NumberGenerator::get().createLineageId()))}));

    _SimulationFacade::get()->addAndSelectSimulationData(std::move(content));
    EditorModel::get().update();

    printOverlayMessage("Spawning point created");
}
