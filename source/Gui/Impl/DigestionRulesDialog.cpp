#include "DigestionRulesDialog.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>

#include <imgui.h>

#include <Fonts/IconsFontAwesome5.h>

#include "AlienGui.h"
#include "StyleService.h"

namespace
{
    auto const DialogSize = RealVector2D(640.0f, 380.0f);
    auto constexpr ButtonAreaHeight = 50.0f;
    auto constexpr ColorColumnWidth = 64.0f;
    auto constexpr AddRuleButtonText = ICON_FA_PLUS "  Add rule";

    void setupColorColumn(char const* name)
    {
        ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthFixed, std::max(scale(ColorColumnWidth), ImGui::CalcTextSize(name).x));
    }

    void selectReactantColor(DigestionRule& rule, int color)
    {
        if (color == rule.inputColor2.value) {
            rule.inputColor2.value = rule.inputColor1;
        }
        rule.inputColor1 = color;
    }

    void selectSecondReactantColor(DigestionRule& rule, int color)
    {
        if (!rule.inputColor2.enabled) {
            rule.inputShare1 = DigestionRule().inputShare1;
        }
        rule.inputColor2 = {.value = color, .enabled = true};
    }

    void sliderRatio(DigestionRule& rule)
    {
        auto percentage = toInt(std::round(rule.getInputShare1() * 100.0f));
        auto text = std::to_string(percentage) + " : " + std::to_string(100 - percentage);
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
        if (ImGui::SliderInt("##ratio", &percentage, 0, 100, text.c_str())) {
            rule.inputShare1 = toFloat(percentage) / 100.0f;
        }
    }

    void removeRule(DigestionRules& rules, int index)
    {
        std::shift_left(rules.rules + index, rules.rules + rules.numRules, 1);
        --rules.numRules;
        rules.rules[rules.numRules] = DigestionRule();
    }
}

DigestionRulesDialog::DigestionRulesDialog()
    : _modalWindow("", DialogSize)
{}

void DigestionRulesDialog::open(std::string const& title, ColorVector<FloatColorRGB> const& customizationColors, DigestionRules const& rules)
{
    _customizationColors = customizationColors;
    _rules = rules;
    _modalWindow.setTitle(title);
    _modalWindow.open();
}

void DigestionRulesDialog::process(DigestionRules& value)
{
    _modalWindow.process([&] { processContent(value); });
}

void DigestionRulesDialog::processContent(DigestionRules& value)
{
    if (ImGui::BeginChild("##rules", ImVec2(0, -scale(ButtonAreaHeight)), false)) {
        processRulesTable();
    }
    ImGui::EndChild();

    AlienGui::Separator();

    if (AlienGui::Button("Adopt")) {
        value = _rules;
        _modalWindow.close();
    }
    ImGui::SetItemDefaultFocus();

    ImGui::SameLine();
    if (AlienGui::Button("Cancel")) {
        _modalWindow.close();
    }

    processAddRuleButton();
}

void DigestionRulesDialog::processRulesTable()
{
    std::optional<int> removedIndex;
    if (ImGui::BeginTable("##digestionRules", 7, ImGuiTableFlags_SizingStretchSame)) {
        setupColorColumn("Digestor");
        setupColorColumn("Reactant");
        setupColorColumn("Second reactant");
        ImGui::TableSetupColumn("Ratio");
        ImGui::TableSetupColumn("Efficiency");
        setupColorColumn("Byproduct");
        ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableHeadersRow();
        auto index = 0;
        for (auto& rule : std::span(_rules.rules, _rules.numRules)) {
            ImGui::PushID(index);
            if (processRule(rule)) {
                removedIndex = index;
            }
            ImGui::PopID();
            ++index;
        }
        ImGui::EndTable();
    }
    if (removedIndex.has_value()) {
        removeRule(_rules, removedIndex.value());
    }
}

bool DigestionRulesDialog::processRule(DigestionRule& rule)
{
    auto comboParameters = AlienGui::ComboColorParameters().textWidth(0).customizationColors(_customizationColors);

    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::PushID("digestor");
    AlienGui::ComboColor(comboParameters, rule.digestorColor);
    ImGui::PopID();

    ImGui::TableNextColumn();
    ImGui::PushID("reactant");
    auto reactantColor = rule.inputColor1;
    AlienGui::ComboColor(comboParameters, reactantColor);
    if (reactantColor != rule.inputColor1) {
        selectReactantColor(rule, reactantColor);
    }
    ImGui::PopID();

    ImGui::TableNextColumn();
    processSecondReactantColor(rule);

    ImGui::TableNextColumn();
    if (rule.inputColor2.enabled) {
        sliderRatio(rule);
    }

    ImGui::TableNextColumn();
    AlienGui::SliderFloat(AlienGui::SliderFloatParameters().id("efficiency").min(0.0f).max(1.0f).format("%.2f").textWidth(0), &rule.efficiency);

    ImGui::TableNextColumn();
    if (rule.efficiency < 1.0f) {
        ImGui::PushID("byproduct");
        AlienGui::ComboColor(comboParameters, rule.byproductColor);
        ImGui::PopID();
    }

    ImGui::TableNextColumn();
    return AlienGui::ActionButton(AlienGui::ActionButtonParameters().buttonText(ICON_FA_TRASH).tooltip("Remove the rule"));
}

void DigestionRulesDialog::processSecondReactantColor(DigestionRule& rule)
{
    ImGui::PushID("secondReactant");

    auto comboPos = ImGui::GetCursorScreenPos();
    auto comboWidth = ImGui::GetContentRegionAvail().x;

    ImGui::SetNextItemWidth(comboWidth);
    if (ImGui::BeginCombo("##combo", "")) {
        auto isNone = !rule.inputColor2.enabled;
        if (ImGui::Selectable("None", isNone)) {
            rule.inputColor2.enabled = false;
        }
        if (isNone) {
            ImGui::SetItemDefaultFocus();
        }
        for (int color = 0; color < MAX_COLORS; ++color) {
            ImGui::PushID(color);
            ImGui::BeginDisabled(color == rule.inputColor1);
            auto isSelected = !isNone && rule.inputColor2.value == color;
            if (ImGui::Selectable("##color", isSelected)) {
                selectSecondReactantColor(rule, color);
            }
            ImGui::SameLine();
            AlienGui::ColorField(_customizationColors[color].toRgbColor(), scaleInverse(comboWidth) - 25.0f, scaleInverse(ImGui::GetTextLineHeight()));
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
            ImGui::EndDisabled();
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }

    auto const& padding = ImGui::GetStyle().FramePadding;
    auto drawList = ImGui::GetWindowDrawList();
    if (!rule.inputColor2.enabled) {
        drawList->AddText({comboPos.x + padding.x, comboPos.y + padding.y}, ImGui::GetColorU32(ImGuiCol_TextDisabled), "None");
    } else {
        float h, s, v;
        AlienGui::ConvertRGBtoHSV(_customizationColors[rule.inputColor2.value].toRgbColor(), h, s, v);
        drawList->AddRectFilled(
            ImVec2(comboPos.x + padding.x, comboPos.y + padding.y),
            ImVec2(comboPos.x + comboWidth - scale(30.0f) + padding.x, comboPos.y + padding.y + ImGui::GetTextLineHeight()),
            ImColor::HSV(h, s, v));
    }

    ImGui::PopID();
}

void DigestionRulesDialog::processAddRuleButton()
{
    ImGui::SameLine();
    auto buttonWidth = ImGui::CalcTextSize(AddRuleButtonText).x + 2 * ImGui::GetStyle().FramePadding.x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - buttonWidth));

    ImGui::BeginDisabled(_rules.numRules >= MAX_DIGESTION_RULES);
    if (AlienGui::Button(AddRuleButtonText)) {
        ++_rules.numRules;
    }
    ImGui::EndDisabled();
}
