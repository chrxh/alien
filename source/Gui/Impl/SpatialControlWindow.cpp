#include "SpatialControlWindow.h"

#include <imgui.h>

#include <Fonts/IconsFontAwesome5.h>

#include <Base/GlobalSettings.h>
#include <Base/StringHelper.h>

#include <Engine/Interface/SimulationFacade.h>

#include "AlienGui.h"
#include "ResizeWorldDialog.h"
#include "StyleService.h"
#include "Viewport.h"
#include <Engine/Interface/SimulationFacade.h>

namespace
{
    void drawCoordinatePair(std::string const& first, std::string const& second)
    {
        ImGui::TextUnformatted(first.c_str());
        ImGui::SameLine(0, 0);
        ImGui::PushStyleColor(ImGuiCol_Text, Const::TextDecentColor.Value);
        ImGui::TextUnformatted(" | ");
        ImGui::PopStyleColor();
        ImGui::SameLine(0, 0);
        ImGui::TextUnformatted(second.c_str());
    }
}

void SpatialControlWindow::initIntern()
{

    ResizeWorldDialog::get().setup();

    auto& settings = GlobalSettings::get();
    Viewport::get().setZoomSensitivity(settings.getValue("windows.spatial control.zoom sensitivity", Viewport::get().getZoomSensitivity()));
}

SpatialControlWindow::SpatialControlWindow()
    : AlienWindow("Spatial control", "windows.spatial control", true, false, {1517.0f, 162.0f}, {341.0f, 397.0f})
{
    _defaultStackingRank = 1;
}

void SpatialControlWindow::shutdownIntern()
{
    auto& settings = GlobalSettings::get();
    settings.setValue("windows.spatial control.zoom sensitivity", Viewport::get().getZoomSensitivity());
}

void SpatialControlWindow::processIntern()
{
    processToolbar();

    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Spacing();

    if (ImGui::BeginChild("##", ImVec2(0, 0), false, ImGuiWindowFlags_HorizontalScrollbar)) {

        ImGui::PushStyleColor(ImGuiCol_Text, Const::TextDecentColor.Value);
        ImGui::Text("World size");
        ImGui::PopStyleColor();
        ImGui::PushFont(StyleService::get().getLargeFont());
        auto worldSize = _SimulationFacade::get()->getWorldSize();
        drawCoordinatePair(StringHelper::format(worldSize.x), StringHelper::format(worldSize.y));
        ImGui::PopFont();

        ImGui::PushStyleColor(ImGuiCol_Text, Const::TextDecentColor.Value);
        ImGui::Text("Zoom factor");
        ImGui::PopStyleColor();
        ImGui::PushFont(StyleService::get().getLargeFont());
        ImGui::TextUnformatted(StringHelper::format(Viewport::get().getZoomFactor(), 2).c_str());
        ImGui::PopFont();

        ImGui::PushStyleColor(ImGuiCol_Text, Const::TextDecentColor.Value);
        ImGui::Text("Center position");
        ImGui::PopStyleColor();
        ImGui::PushFont(StyleService::get().getLargeFont());
        auto centerPos = Viewport::get().getCenterInWorldPos();
        drawCoordinatePair(StringHelper::format(centerPos.x, 1), StringHelper::format(centerPos.y, 1));
        ImGui::PopFont();

        AlienGui::Separator();
        AlienGui::ToggleButton(AlienGui::ToggleButtonParameters().name("Autotracking on selection"), _centerSelection);
        ImGui::Spacing();
        ImGui::Spacing();
        float sensitivity = Viewport::get().getZoomSensitivity();
        if (AlienGui::SliderFloat(AlienGui::SliderFloatParameters().name("Zoom sensitivity").min(1.0f).max(1.1f).textWidth(130).format(""), &sensitivity)) {
            Viewport::get().setZoomSensitivity(sensitivity);
        }
    }
    ImGui::EndChild();
}

void SpatialControlWindow::processBackground()
{
    processCenterOnSelection();
}

void SpatialControlWindow::processToolbar()
{
    AlienGui::Toolbar(
        AlienGui::ToolbarParameters().id("SpatialControl").bottomSeparator(false),
        {AlienGui::ToolbarItem::createButton(AlienGui::ToolbarItemParameters().icon(ICON_FA_SEARCH_PLUS).name("Zoom in").action([&] {
             Viewport::get().setZoomFactor(Viewport::get().getZoomFactor() * 2);
         })),
         AlienGui::ToolbarItem::createButton(AlienGui::ToolbarItemParameters().icon(ICON_FA_SEARCH_MINUS).name("Zoom out").action([&] {
             Viewport::get().setZoomFactor(Viewport::get().getZoomFactor() / 2);
         })),
         AlienGui::ToolbarItem::createButton(AlienGui::ToolbarItemParameters().icon(ICON_FA_CROSSHAIRS).name("Center").action([&] {
             Viewport::get().setZoomFactor(1.0f);
             auto worldSize = toRealVector2D(_SimulationFacade::get()->getWorldSize());
             Viewport::get().setCenterInWorldPos({worldSize.x / 2, worldSize.y / 2});
         })),
         AlienGui::ToolbarItem::createSeparator(),
         AlienGui::ToolbarItem::createButton(
             AlienGui::ToolbarItemParameters().icon(ICON_FA_CROP_ALT).name("Resize").action([&] { ResizeWorldDialog::get().open(); }))});
}

void SpatialControlWindow::processCenterOnSelection()
{
    if (_centerSelection && _SimulationFacade::get()->isSimulationRunning()) {
        auto shallowData = _SimulationFacade::get()->getSelectionShallowData();
        if (shallowData.numObjects > 0 || shallowData.numEnergyParticles > 0 || shallowData.numSpawningPoints > 0) {
            Viewport::get().setCenterInWorldPos({shallowData.centerPosX, shallowData.centerPosY});
        }
    }
}
