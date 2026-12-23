#include "AlienGui.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ranges>
#include <span>

#include <boost/algorithm/string.hpp>
#include <boost/range/adaptors.hpp>

#include <imgui.h>
#include <imgui_internal.h>

#include <Fonts/IconsFontAwesome5.h>

#include <Base/Math.h>
#include <Base/Resources.h>
#include <Base/StringHelper.h>
#include <Base/WebLinkHelper.h>

#include <Data/Colors.h>
#include <Data/EngineConstants.h>
#include <Data/SimulationParameters.h>

#include "ColorMatrixDialog.h"
#include "DigestionRulesDialog.h"
#include "GenericFileDialog.h"
#include "HelpStrings.h"
#include "LayerColorPalette.h"
#include "OverlayController.h"
#include "StyleService.h"

namespace
{
    auto constexpr HoveredTimer = 0.5f;
    auto constexpr GroupAccentBarWidth = 3.0f;
    auto constexpr SmallIconScale = 0.8f;
    auto constexpr ChipPaddingX = 8.0f;
    auto constexpr ChipPaddingY = 2.0f;
    auto constexpr ChipDotTextSpacing = 6.0f;
    auto constexpr TabMarkerSize = 11.0f;
    auto constexpr TabMarkerRounding = 3.0f;
    auto constexpr MaxTabWidthInFontSizes = 20.0f;
    auto constexpr GroupStyleTransparentTabColors = std::array{ImGuiCol_Tab, ImGuiCol_TabHovered, ImGuiCol_TabSelected};
    auto constexpr MinColorMatrixWidth = 50.0f;
    auto constexpr ColorMatrixGrabSize = 4.0f;
    auto constexpr ReadOnlyCellPadding = 1.0f;
    auto constexpr MaxFilterWidth = 400.0f;
    auto constexpr FilterClearButtonWidth = 28.0f;
    auto constexpr FilterIconIndent = 6.0f;
    auto constexpr ChoiceBarRounding = 8.0f;
    auto constexpr ChoiceBarInset = 2.0f;
    auto constexpr ChoiceBarMinLabelMargin = 8.0f;

    bool isColorVectorDefault(FloatColorRGB* value, ColorVector<FloatColorRGB> const& defaultValue)
    {
        for (int color = 0; color < MAX_COLORS; ++color) {
            if (value[color] != defaultValue[color]) {
                return false;
            }
        }
        return true;
    }

    void copyColorVector(FloatColorRGB* target, ColorVector<FloatColorRGB> const& source)
    {
        for (int color = 0; color < MAX_COLORS; ++color) {
            target[color] = source[color];
        }
    }

    void colorButton(FloatColorRGB& color, int colorIndex, float width)
    {
        auto imGuiColor = ImVec4(color.r, color.g, color.b, 1.0f);
        if (ImGui::ColorButton("##color", imGuiColor, ImGuiColorEditFlags_NoBorder, ImVec2(width, ImGui::GetFrameHeight()))) {
            ImGui::OpenPopup("colorpicker");
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Color %d", colorIndex + 1);
        }
        if (ImGui::BeginPopup("colorpicker")) {
            ImGui::Text("Please choose a color");
            ImGui::Separator();
            ImGui::ColorPicker4("##picker", (float*)&imGuiColor, ImGuiColorEditFlags_NoSidePreview | ImGuiColorEditFlags_NoSmallPreview);
            ImGui::EndPopup();
        }

        color.r = ImColor(imGuiColor).Value.x;
        color.g = ImColor(imGuiColor).Value.y;
        color.b = ImColor(imGuiColor).Value.z;
    }

    void drawVerticalText(std::string const& text, ImVec2 const& targetCenter)
    {
        auto origCursorPos = ImGui::GetCursorPos();

        ImGui::SetCursorPos(targetCenter);
        auto targetCenterScreenPos = ImGui::GetCursorScreenPos();
        auto drawList = ImGui::GetWindowDrawList();
        auto startIndex = drawList->VtxBuffer.Size;
        ImGui::TextUnformatted(text.c_str());

        auto& vertices = drawList->VtxBuffer;
        ImVec2 lower(FLT_MAX, FLT_MAX), upper(-FLT_MAX, -FLT_MAX);
        for (int i = startIndex; i < vertices.Size; ++i) {
            lower = ImMin(lower, vertices[i].pos);
            upper = ImMax(upper, vertices[i].pos);
        }
        ImVec2 center((lower.x + upper.x) / 2, (lower.y + upper.y) / 2);
        for (int i = startIndex; i < vertices.Size; ++i) {
            ImVec2 relative(vertices[i].pos.x - center.x, vertices[i].pos.y - center.y);
            vertices[i].pos = ImVec2(targetCenterScreenPos.x + relative.y, targetCenterScreenPos.y - relative.x);
        }

        ImGui::SetCursorPos(origCursorPos);
    }
}

std::unordered_set<unsigned int> AlienGui::_expandedColorControlIds;
std::vector<ImGuiID> AlienGui::_treeNodeIdStack;
std::unordered_map<unsigned int, TreeNodeInfo> AlienGui::_treeNodeInfoById;
std::unordered_map<std::string, bool> AlienGui::_savedTreeNodeStatesByName;
std::vector<AlienGui::TabBarStyle> AlienGui::_tabBarStyleStack;
std::unordered_map<unsigned int, int> AlienGui::_selectedTabIndexByTabBarId;
std::unordered_map<unsigned int, int> AlienGui::_signalMemorySelection;

int AlienGui::_rotationStartIndex = 0;
bool* AlienGui::_menuButtonToggled = nullptr;
bool AlienGui::_menuButtonToToggle = false;
bool AlienGui::_menuBarVisible = false;

void AlienGui::HelpMarker(std::string const& text)
{
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, Const::TextInfoColor.Value);
    ImGui::Text(ICON_FA_QUESTION_CIRCLE);
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered()) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 35.0f);
        ImGui::TextUnformatted(text.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void AlienGui::WebLink(std::string const& text, std::string const& url, std::optional<std::string> const& tooltip)
{
    if (ImGui::TextLink(text.c_str())) {
        WebLinkHelper::openInBrowser(url);
    }
    Tooltip(TooltipParameters().text(tooltip.value_or("Open " + url + " in the browser.")));
}

void AlienGui::PrivacyPolicyLink(std::string const& tooltip)
{
    WebLink("Privacy policy", Const::PrivacyPolicyURL, tooltip);
}

bool AlienGui::SliderFloat(SliderFloatParameters const& parameters, float* value, bool* enabled, bool* pinned)
{
    return BasicSlider(parameters, value, enabled, pinned);
}

bool AlienGui::SliderInt(SliderIntParameters const& parameters, int* value, bool* enabled, bool* pinned)
{
    return BasicSlider(parameters, value, enabled, pinned);
}

bool AlienGui::SliderFloat2(SliderFloat2Parameters const& parameters, float& valueX, float& valueY)
{
    ImGui::PushID(parameters._name.c_str());

    auto constexpr MousePickerButtonWidth = 22.0f;

    auto mousePickerButtonTotalWidth = parameters._getMousePickerEnabledFunc ? scale(MousePickerButtonWidth) + ImGui::GetStyle().FramePadding.x : 0.0f;
    auto sliderWidth = (ImGui::GetContentRegionAvail().x - scale(parameters._textWidth) - mousePickerButtonTotalWidth);
    ImGui::SetNextItemWidth(sliderWidth);
    bool result = ImGui::SliderFloat("##sliderX", &valueX, parameters._min.x, parameters._max.x, parameters._format.c_str(), 0);

    // Mouse picker
    if (parameters._getMousePickerEnabledFunc) {
        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() - ImGui::GetStyle().FramePadding.x);
        auto mousePickerEnabled = parameters._getMousePickerEnabledFunc.value()();
        if (AlienGui::SelectableButton(AlienGui::SelectableButtonParameters().name(ICON_FA_CROSSHAIRS).width(MousePickerButtonWidth), mousePickerEnabled)) {
            parameters._setMousePickerEnabledFunc.value()(mousePickerEnabled);
            if (mousePickerEnabled) {
                OverlayController::get().showMessage("Select a position in the simulation view");
            }
        }
        AlienGui::Tooltip(AlienGui::TooltipParameters().text("Select a position with the mouse"));
        if (parameters._getMousePickerEnabledFunc.value()()) {
            if (auto pos = parameters._getMousePickerPositionFunc.value()()) {
                valueX = pos->x;
                valueY = pos->y;
            }
        }
    }

    // Revert button
    if (parameters._defaultValue) {
        ImGui::SameLine();

        ImGui::BeginDisabled(valueX == parameters._defaultValue->x && valueY == parameters._defaultValue->y);
        if (AlienGui::RevertButton(parameters._name)) {
            valueX = parameters._defaultValue->x;
            valueY = parameters._defaultValue->y;
        }
        ImGui::EndDisabled();
    }

    // Label
    if (!parameters._name.empty()) {
        ImGui::SameLine();
        AlienGui::Text(TextParameters().text(parameters._name.c_str()).highlightedSubString(parameters._highlightedSubString));
    }

    // Tooltip
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }
    ImGui::SetNextItemWidth(sliderWidth);
    result |= ImGui::SliderFloat("##sliderY", &valueY, parameters._min.y, parameters._max.y, parameters._format.c_str(), 0);

    ImGui::PopID();
    return result;
}

void AlienGui::SliderInputFloat(SliderInputFloatParameters const& parameters, float& value)
{
    auto textWidth = StyleService::get().scale(parameters._textWidth);
    auto inputWidth = StyleService::get().scale(parameters._inputWidth);
    ImGui::PushID(parameters._id.c_str());
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - textWidth - inputWidth - ImGui::GetStyle().FramePadding.x * 2);
    ImGui::SliderFloat(("##slider" + parameters._name).c_str(), &value, parameters._min, parameters._max, parameters._format.c_str());
    ImGui::SameLine();
    ImGui::SetNextItemWidth(inputWidth);
    ImGui::InputFloat(("##input" + parameters._name).c_str(), &value, 0, 0, parameters._format.c_str());
    ImGui::SameLine();
    AlienGui::Text(AlienGui::TextParameters().text(parameters._name.c_str()));
    ImGui::PopID();
}

bool AlienGui::InputInt(InputIntParameters const& parameters, int& value, bool* enabled)
{
    ImGui::PushID(parameters._name.c_str());
    auto textWidth = scale(parameters._textWidth);
    auto infinityButtonWidth = 30.0f;
    auto isInfinity = value == std::numeric_limits<int>::max();
    auto showInfinity = parameters._infinity && (!parameters._readOnly || isInfinity);

    auto result = false;
    if (enabled) {
        result |= ImGui::Checkbox("###checkbox", enabled);
        if (!(*enabled) && parameters._disabledValue) {
            value = *parameters._disabledValue;
        }
        ImGui::BeginDisabled(!(*enabled));
        ImGui::SameLine();
    }

    auto inputWidth = ImGui::GetContentRegionAvail().x - textWidth;
    if (showInfinity) {
        inputWidth -= scale(infinityButtonWidth) + ImGui::GetStyle().FramePadding.x;
    }
    auto const plusMinusButtonWidth = scale(22.0f);

    if (parameters._readOnly) {
        ImGui::BeginDisabled();
    }

    // Draw input field
    if (!isInfinity) {
        ImGui::SetNextItemWidth(inputWidth - 2 * ImGui::GetStyle().FramePadding.x - 2 * plusMinusButtonWidth);
        auto valueAsFloat = toFloat(value);
        result |= ImGui::InputFloat("###input", &valueAsFloat, 0, 0, "%.0f");
        value = toInt(valueAsFloat);

    } else {
        std::string text = "Infinity";
        result |= InputText(
            InputTextParameters().readOnly(true).width(inputWidth - 2 * ImGui::GetStyle().FramePadding.x - 2 * plusMinusButtonWidth).textWidth(0), text);
    }

    // Draw infinity button if applicable
    if (showInfinity) {
        ImGui::SameLine();
        MoveTickLeft();

        ImGui::BeginDisabled(parameters._readOnly);
        if (SelectableButton(SelectableButtonParameters().name(ICON_FA_INFINITY).tooltip(parameters._tooltip).width(infinityButtonWidth), isInfinity)) {
            if (isInfinity) {
                value = std::numeric_limits<int>::max();
            } else {
                value = 1;
            }
        }
        ImGui::EndDisabled();
    }
    // Draw + and - buttons
    if (isInfinity) {
        ImGui::BeginDisabled();
    }
    ImGui::SameLine();
    MoveTickLeft();
    if (ImGui::Button("-", {plusMinusButtonWidth, 0.0f})) {
        result = true;
        --value;
    }
    if (ImGui::IsItemHovered() && ImGui::IsItemActive()) {
        if (ImGui::GetIO().MouseDownDuration[0] > 0.5f) {
            --value;
        }
    }
    ImGui::SameLine();
    MoveTickLeft();
    if (ImGui::Button("+", {plusMinusButtonWidth, 0.0f})) {
        ++value;
        result = true;
    }
    if (ImGui::IsItemHovered() && ImGui::IsItemActive()) {
        if (ImGui::GetIO().MouseDownDuration[0] > 0.5f) {
            ++value;
        }
    }
    if (isInfinity) {
        ImGui::EndDisabled();
    }
    if (parameters._readOnly) {
        ImGui::EndDisabled();
    }

    // Draw revert button
    if (parameters._defaultValue) {
        ImGui::SameLine();
        ImGui::BeginDisabled(value == *parameters._defaultValue);
        if (RevertButton(parameters._name)) {
            value = *parameters._defaultValue;
            result = true;
        }
        ImGui::EndDisabled();
    }

    ImGui::SameLine();
    if (enabled) {
        ImGui::EndDisabled();
    }
    drawTextWithInfoLabel(parameters._name, parameters._infoLabel);
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    ImGui::PopID();
    return result;
}

namespace
{
    template <typename Parameters, typename T, typename Callable>
    bool optionalWidgetAdaptor(Parameters parameters, std::optional<T>& optionalValue, T const& defaultValue, Callable const& func)
    {
        auto newParameters = parameters;

        auto enabled = optionalValue.has_value();
        auto value = optionalValue.value_or(parameters._defaultValue.value_or(defaultValue));
        auto result = func(newParameters, value, &enabled);
        result |= (optionalValue.has_value() != enabled);
        optionalValue = enabled ? std::make_optional(value) : std::nullopt;
        return result;
    }
}

bool AlienGui::InputOptionalInt(InputIntParameters const& parameters, std::optional<int>& optValue)
{
    return optionalWidgetAdaptor(parameters, optValue, 0, &AlienGui::InputInt);
}

bool AlienGui::InputOptionalFloat(InputFloatParameters const& parameters, std::optional<float>& optValue)
{
    auto enabled = optValue.has_value();
    auto value = optValue.value_or(parameters._defaultValue.value_or(0.0f));

    ImGui::PushID(parameters._id.c_str());
    ImGui::PushID(parameters._name.c_str());
    auto textWidth = StyleService::get().scale(parameters._textWidth);

    ImGui::Checkbox("##optEnabled", &enabled);
    ImGui::SameLine();
    ImGui::BeginDisabled(!enabled || parameters._readOnly);
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - textWidth);
    ImGuiInputTextFlags flags = (!enabled || parameters._readOnly) ? ImGuiInputTextFlags_ReadOnly : ImGuiInputTextFlags_None;
    auto result = ImGui::InputFloat(("##" + parameters._name).c_str(), &value, parameters._step, 0, parameters._format.c_str(), flags);
    ImGui::EndDisabled();
    ImGui::SameLine();
    drawTextWithInfoLabel(parameters._name, parameters._infoLabel);
    if (parameters._tooltip) {
        HelpMarker(*parameters._tooltip);
    }
    ImGui::PopID();
    ImGui::PopID();

    optValue = enabled ? std::make_optional(value) : std::nullopt;
    return result;
}

bool AlienGui::InputFloat(InputFloatParameters const& parameters, float& value)
{
    ImGui::PushID(parameters._id.c_str());
    auto textWidth = StyleService::get().scale(parameters._textWidth);

    ImGuiInputTextFlags flags = parameters._readOnly ? ImGuiInputTextFlags_ReadOnly : ImGuiInputTextFlags_None;
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - textWidth);
    ImGui::BeginDisabled(parameters._readOnly);
    auto result = ImGui::InputFloat(("##" + parameters._name).c_str(), &value, parameters._step, 0, parameters._format.c_str(), flags);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (parameters._defaultValue) {
        ImGui::BeginDisabled(value == *parameters._defaultValue);
        if (RevertButton(parameters._name)) {
            value = *parameters._defaultValue;
            result = true;
        }
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    drawTextWithInfoLabel(parameters._name, parameters._infoLabel);

    if (parameters._tooltip) {
        HelpMarker(*parameters._tooltip);
    }
    ImGui::PopID();
    return result;
}

void AlienGui::InputFloat2(InputFloat2Parameters const& parameters, float& value1, float& value2)
{
    auto textWidth = StyleService::get().scale(parameters._textWidth);

    ImGuiInputTextFlags flags = parameters._readOnly ? ImGuiInputTextFlags_ReadOnly : ImGuiInputTextFlags_None;
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - textWidth);
    static float value[2];
    value[0] = value1;
    value[1] = value2;

    ImGui::BeginDisabled(parameters._readOnly);
    ImGui::InputFloat2(("##" + parameters._name).c_str(), value, parameters._format.c_str(), flags);
    ImGui::EndDisabled();

    value1 = value[0];
    value2 = value[1];
    ImGui::SameLine();
    if (parameters._defaultValue1 && parameters._defaultValue2) {
        ImGui::BeginDisabled(value1 == *parameters._defaultValue1 && value2 == *parameters._defaultValue2);
        if (RevertButton(parameters._name)) {
            value1 = *parameters._defaultValue1;
            value2 = *parameters._defaultValue2;
        }
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    AlienGui::Text(AlienGui::TextParameters().text(parameters._name.c_str()));

    if (parameters._tooltip) {
        HelpMarker(*parameters._tooltip);
    }
}

bool AlienGui::ColorField(uint32_t cellColor, float width, float height)
{
    if (width == 0) {
        width = 30.0f;
    }

    if (height == 0) {
        height = scaleInverse(ImGui::GetTextLineHeight() + ImGui::GetStyle().FramePadding.y * 2);
    }

    float h, s, v;
    AlienGui::ConvertRGBtoHSV(cellColor, h, s, v);
    ImGui::PushStyleColor(ImGuiCol_Button, (ImVec4)ImColor::HSV(h, s, v));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, (ImVec4)ImColor::HSV(h, s, v));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, (ImVec4)ImColor::HSV(h, s, v));
    auto result = ImGui::Button("##button", ImVec2(scale(width), scale(height)));
    ImGui::PopStyleColor(3);

    return result;
}

void AlienGui::CheckboxColorMatrix(CheckboxColorMatrixParameters const& parameters, bool (&value)[MAX_COLORS][MAX_COLORS], ColorMatrixDialog<bool>& dialog)
{
    ExpandedColorMatrixParameters<bool> matrixParameters;
    matrixParameters._name = parameters._name;
    matrixParameters._textWidth = parameters._textWidth;
    matrixParameters._customizationColors = parameters._customizationColors;
    matrixParameters._defaultValue = parameters._defaultValue;
    matrixParameters._tooltip = parameters._tooltip;
    matrixParameters._highlightedSubString = parameters._highlightedSubString;
    matrixParameters._rowLabel = parameters._rowLabel;
    matrixParameters._columnLabel = parameters._columnLabel;
    matrixParameters._disableDiagonal = parameters._disableDiagonal;
    BasicInputColorMatrix<bool>(matrixParameters, value, dialog);
}

void AlienGui::InputIntColorMatrix(InputIntColorMatrixParameters const& parameters, int (&value)[MAX_COLORS][MAX_COLORS], ColorMatrixDialog<int>& dialog)
{
    ExpandedColorMatrixParameters<int> matrixParameters;
    matrixParameters._name = parameters._name;
    matrixParameters._min = parameters._min;
    matrixParameters._max = parameters._max;
    matrixParameters._format = "%d";
    matrixParameters._logarithmic = parameters._logarithmic;
    matrixParameters._textWidth = parameters._textWidth;
    matrixParameters._customizationColors = parameters._customizationColors;
    matrixParameters._defaultValue = parameters._defaultValue;
    matrixParameters._tooltip = parameters._tooltip;
    matrixParameters._highlightedSubString = parameters._highlightedSubString;
    BasicInputColorMatrix<int>(matrixParameters, value, dialog);
}

void AlienGui::InputFloatColorMatrix(
    InputFloatColorMatrixParameters const& parameters,
    float (&value)[MAX_COLORS][MAX_COLORS],
    ColorMatrixDialog<float>& dialog,
    bool* enabled)
{
    ExpandedColorMatrixParameters<float> matrixParameters;
    matrixParameters._name = parameters._name;
    matrixParameters._min = parameters._min;
    matrixParameters._max = parameters._max;
    matrixParameters._logarithmic = parameters._logarithmic;
    matrixParameters._format = parameters._format;
    matrixParameters._textWidth = parameters._textWidth;
    matrixParameters._customizationColors = parameters._customizationColors;
    matrixParameters._defaultValue = parameters._defaultValue;
    matrixParameters._tooltip = parameters._tooltip;
    matrixParameters._disabledValue = parameters._disabledValue;
    matrixParameters._highlightedSubString = parameters._highlightedSubString;
    BasicInputColorMatrix<float>(matrixParameters, value, dialog, enabled);
}

namespace
{
    float calcHelpMarkerWidthWithoutLabel(std::string const& name, std::optional<std::string> const& tooltip)
    {
        if (!name.empty() || !tooltip.has_value()) {
            return 0.0f;
        }
        return ImGui::GetStyle().ItemSpacing.x + ImGui::CalcTextSize(ICON_FA_QUESTION_CIRCLE).x;
    }
}

bool AlienGui::InputText(InputTextParameters const& parameters, char* buffer, int bufferSize)
{
    auto width = parameters._width != 0.0f ? scale(parameters._width) : ImGui::GetContentRegionAvail().x;
    auto embeddedButtonWidth = scale(30.0f) + ImGui::GetStyle().FramePadding.x;
    auto embeddedButtonsWidth = (parameters._folderButton ? embeddedButtonWidth : 0) + (parameters._generateValueFunc ? embeddedButtonWidth : 0);
    auto labelWidth = scale(parameters._textWidth) + calcHelpMarkerWidthWithoutLabel(parameters._name, parameters._tooltip);
    ImGui::SetNextItemWidth(width - labelWidth - embeddedButtonsWidth);
    if (parameters._monospaceFont) {
        ImGui::PushFont(StyleService::get().getMonospaceMediumFont());
    }
    if (parameters._bold) {
        ImGui::PushFont(StyleService::get().getSmallBoldFont());
    }
    ImGuiInputTextFlags flags = 0;
    if (parameters._readOnly) {
        flags |= ImGuiInputTextFlags_ReadOnly;
        ImGui::BeginDisabled();
    }
    if (parameters._password) {
        flags |= ImGuiInputTextFlags_Password;
    }
    auto result = [&] {
        if (!parameters._hint.empty()) {
            return ImGui::InputTextWithHint(("##" + parameters._hint).c_str(), parameters._hint.c_str(), buffer, bufferSize, flags);
        }
        return ImGui::InputText(("##" + parameters._name).c_str(), buffer, bufferSize, flags);
    }();
    if (parameters._readOnly) {
        ImGui::EndDisabled();
    }

    if (parameters._monospaceFont || parameters._bold) {
        ImGui::PopFont();
    }
    if (parameters._folderButton) {
        ImGui::SameLine();
        static std::string selectedFolder;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() - ImGui::GetStyle().FramePadding.x);
        if (ImGui::Button(ICON_FA_FOLDER_OPEN, {scale(30.0f), 0})) {
            GenericFileDialog::get().showOpenFileDialog(
                "Select directory", "", std::string(buffer), [&](std::filesystem::path const& path) { selectedFolder = path.string(); });
        }
        if (!selectedFolder.empty()) {
            auto folderLength = std::min(toInt(selectedFolder.size()), bufferSize);
            selectedFolder.copy(buffer, folderLength);
            if (folderLength < bufferSize) {
                buffer[folderLength] = '\0';
            }
            selectedFolder.clear();
            result = true;
        }
    }
    if (parameters._generateValueFunc) {
        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() - ImGui::GetStyle().FramePadding.x);
        if (ImGui::Button(ICON_FA_DICE, {scale(30.0f), 0})) {
            StringHelper::copy(buffer, bufferSize, (*parameters._generateValueFunc)());
            result = true;
        }
        AlienGui::Tooltip(AlienGui::TooltipParameters().text("Generate a random name"));
    }
    if (parameters._defaultValue) {
        ImGui::SameLine();
        ImGui::BeginDisabled(std::string(buffer) == *parameters._defaultValue);
        if (RevertButton(parameters._name)) {
            StringHelper::copy(buffer, bufferSize, *parameters._defaultValue);
            result = true;
        }
        ImGui::EndDisabled();
    }
    if (!parameters._name.empty()) {
        ImGui::SameLine();
        AlienGui::Text(TextParameters().text(parameters._name.c_str()).highlightedSubString(parameters._highlightedSubString));
    }
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    return result;
}

bool AlienGui::InputText(InputTextParameters const& parameters, std::string& text)
{
    static char buffer[1024];
    StringHelper::copy(buffer, IM_ARRAYSIZE(buffer), text);
    auto result = AlienGui::InputText(parameters, buffer, IM_ARRAYSIZE(buffer));
    text = std::string(buffer);

    return result;
}

namespace
{
    float calcSmallIconWidth(std::string const& icon)
    {
        return ImGui::GetFont()->CalcTextSizeA(ImGui::GetFontSize() * SmallIconScale, FLT_MAX, 0.0f, icon.c_str()).x;
    }
}

bool AlienGui::InputFilter(InputFilterParameters const& parameters, std::string& filter)
{
    auto width = std::min(parameters._width != 0.0f ? parameters._width : scaleInverse(ImGui::GetContentRegionAvail().x), MaxFilterWidth);

    auto filterActive = !filter.empty();
    auto framePadding = ImGui::GetStyle().FramePadding;
    auto iconWidth = calcSmallIconWidth(ICON_FA_FILTER);
    if (filterActive) {
        ImGui::PushStyleColor(ImGuiCol_FrameBg, Const::AccentDeepColor.Value);
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, Const::AccentDeepColor.Value);
        ImGui::PushStyleColor(ImGuiCol_FrameBgActive, Const::AccentDeepColor.Value);
        ImGui::PushStyleColor(ImGuiCol_Border, Const::AccentLineColor.Value);
        ImGui::PushStyleColor(ImGuiCol_Text, Const::TextStrongColor.Value);
        ImGui::PushStyleColor(ImGuiCol_TextSelectedBg, Const::AccentLineColor.Value);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    }
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {scale(FilterIconIndent) + iconWidth + framePadding.x, framePadding.y});
    auto result = AlienGui::InputText(
        AlienGui::InputTextParameters().hint(parameters._hint).bold(filterActive).textWidth(0).width(width - FilterClearButtonWidth), filter);
    ImGui::PopStyleVar(filterActive ? 2 : 1);
    auto fieldMin = ImGui::GetItemRectMin();
    if (filterActive) {
        ImGui::PopStyleColor(6);
        auto fieldMax = ImGui::GetItemRectMax();

        // Covers the text that scrolls out of the field to the left
        ImGui::GetWindowDrawList()->AddRectFilled(
            {fieldMin.x + 1.0f, fieldMin.y + 1.0f},
            {fieldMin.x + scale(FilterIconIndent) + iconWidth, fieldMax.y - 1.0f},
            Const::AccentDeepColor,
            std::max(0.0f, ImGui::GetStyle().FrameRounding - 1.0f),
            ImDrawFlags_RoundCornersLeft);
    }
    AlienGui::SmallIcon(AlienGui::SmallIconParameters()
                            .icon(ICON_FA_FILTER)
                            .pos({fieldMin.x + scale(FilterIconIndent), fieldMin.y + framePadding.y})
                            .color(filterActive ? Const::AccentColor : Const::TextFaintColor));
    if (ImGui::IsItemDeactivated() && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        filter.clear();
        result = true;
    }
    ImGui::SameLine();

    auto clearable = !filter.empty();
    if (clearable) {
        ImGui::PushStyleColor(ImGuiCol_Button, Const::AccentDeepColor.Value);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, Const::HeaderSelectedHoveredColor.Value);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, Const::HeaderActiveColor.Value);
        ImGui::PushStyleColor(ImGuiCol_Text, Const::AccentColor.Value);
    }
    ImGui::BeginDisabled(!clearable);
    if (AlienGui::Button(ICON_FA_TIMES)) {
        filter.clear();
        result = true;
    }
    ImGui::EndDisabled();
    if (clearable) {
        ImGui::PopStyleColor(4);
    }

    return result;
}

float AlienGui::CalcInputFilterWidth(InputFilterParameters const& parameters)
{
    auto const& style = ImGui::GetStyle();
    auto width = std::min(parameters._width != 0.0f ? parameters._width : scaleInverse(ImGui::GetContentRegionAvail().x), MaxFilterWidth);
    return scale(width - FilterClearButtonWidth) + style.ItemSpacing.x + ImGui::CalcTextSize(ICON_FA_TIMES).x + style.FramePadding.x * 2;
}

bool AlienGui::InputTextMultiline(InputTextMultilineParameters const& parameters, std::string& text)
{
    static char buffer[1024 * 16];
    StringHelper::copy(buffer, IM_ARRAYSIZE(buffer), text);

    auto labelWidth = StyleService::get().scale(parameters._textWidth) + calcHelpMarkerWidthWithoutLabel(parameters._name, parameters._tooltip);
    auto height = parameters._height == 0 ? ImGui::GetContentRegionAvail().y : StyleService::get().scale(parameters._height);

    ImGuiInputTextFlags flags = ImGuiInputTextFlags_Multiline;
    if (parameters._readOnly) {
        flags |= ImGuiInputTextFlags_ReadOnly;
        ImGui::BeginDisabled();
    }
    auto result = ImGui::InputTextEx(
        ("##" + parameters._name).c_str(),
        parameters._hint.c_str(),
        buffer,
        IM_ARRAYSIZE(buffer),
        {ImGui::GetContentRegionAvail().x - labelWidth, height},
        flags);
    if (parameters._readOnly) {
        ImGui::EndDisabled();
    }
    if (!parameters._name.empty()) {
        ImGui::SameLine();
        AlienGui::Text(AlienGui::TextParameters().text(parameters._name.c_str()));
    }
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    text = std::string(buffer);
    return result;
}

namespace
{
    auto vectorGetter = [](void* vec, int idx, const char** outText) {
        auto& vector = *static_cast<std::vector<std::string>*>(vec);
        if (idx < 0 || idx >= static_cast<int>(vector.size())) {
            return false;
        }
        *outText = vector.at(idx).c_str();
        return true;
    };

}

bool AlienGui::Combo(ComboParameters& parameters, int& value, bool* enabled)
{
    auto textWidth = StyleService::get().scale(parameters._textWidth);

    const char** items = new const char*[parameters._values.size()];
    for (int i = 0; i < parameters._values.size(); ++i) {
        items[i] = parameters._values[i].c_str();
    }

    if (parameters._readOnly) {
        ImGui::BeginDisabled();
    }

    auto result = false;
    if (enabled) {
        result |= ImGui::Checkbox(("##checkbox" + parameters._name).c_str(), enabled);
        ImGui::BeginDisabled(!(*enabled));
        ImGui::SameLine();
    }

    ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x - textWidth);
    result |= ImGui::Combo(("##" + parameters._name).c_str(), &value, vectorGetter, static_cast<void*>(&parameters._values), parameters._values.size());
    ImGui::PopItemWidth();

    if (enabled) {
        ImGui::EndDisabled();
    }

    if (parameters._readOnly) {
        ImGui::EndDisabled();
    }

    ImGui::SameLine();
    if (parameters._defaultValue) {
        auto equalEnabledValue = !parameters._defaultEnabledValue || *parameters._defaultEnabledValue == *enabled;
        ImGui::BeginDisabled(value == *parameters._defaultValue && equalEnabledValue);
        if (RevertButton(parameters._name)) {
            value = *parameters._defaultValue;
            *enabled = *parameters._defaultEnabledValue;
            result = true;
        }
        ImGui::EndDisabled();
    }

    ImGui::SameLine();
    drawTextWithInfoLabel(parameters._name, parameters._infoLabel);

    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    delete[] items;
    return result;
}

bool AlienGui::ComboOptional(ComboParameters& parameters, std::optional<int>& value, bool* enabled)
{
    return optionalWidgetAdaptor(parameters, value, 0, &AlienGui::Combo);
}

bool AlienGui::Switcher(SwitcherParameters& parameters, int* value, bool* enabled /*= nullptr*/)
{
    ImGui::PushID(parameters._name.c_str());

    if (parameters._readOnly) {
        ImGui::BeginDisabled();
    }

    // Enable button
    if (enabled) {
        ImGui::Checkbox("##checkbox", enabled);
        ImGui::SameLine();
    }

    // Color dependent button
    auto toggleButtonId = ImGui::GetID("expanded");
    auto isExpanded = parameters._colorDependence && _expandedColorControlIds.contains(toggleButtonId);
    if (parameters._colorDependence) {
        auto buttonResult = Button(isExpanded ? ICON_FA_MINUS_SQUARE "##toggle" : ICON_FA_PLUS_SQUARE "##toggle");
        if (buttonResult) {
            if (isExpanded) {
                _expandedColorControlIds.erase(toggleButtonId);
                isExpanded = false;
            } else {
                _expandedColorControlIds.insert(toggleButtonId);
                isExpanded = true;
            }
        }
        ImGui::SameLine();
    }

    if (enabled) {
        ImGui::BeginDisabled(!(*enabled));
    }

    static auto constexpr buttonWidth = 22.0f;
    auto result = false;
    auto numValues = toInt(parameters._values.size());
    if (numValues == 0) {
        if (enabled) {
            ImGui::EndDisabled();
        }
        if (parameters._readOnly) {
            ImGui::EndDisabled();
        }
        ImGui::PopID();
        return false;
    }

    auto getSwitcherValueText = [&](int valueIndex) { return parameters._values[valueIndex]; };
    auto isUniform = [&] {
        if (!parameters._colorDependence) {
            return true;
        }
        for (int color = 1; color < MAX_COLORS; ++color) {
            if (value[color] != value[0]) {
                return false;
            }
        }
        return true;
    };
    auto getCollapsedText = [&] {
        if (isUniform()) {
            return getSwitcherValueText(value[0]);
        }
        std::vector<std::string> uniqueValues;
        for (int color = 0; color < MAX_COLORS; ++color) {
            auto valueText = getSwitcherValueText(value[color]);
            if (std::ranges::find(uniqueValues, valueText) == uniqueValues.end()) {
                uniqueValues.emplace_back(std::move(valueText));
            }
        }

        std::string result;
        for (auto const& valueText : uniqueValues) {
            if (!result.empty()) {
                result += ", ";
            }
            result += valueText;
        }
        return result;
    };
    auto setAllSwitcherValues = [&](int newValue) {
        auto numRows = parameters._colorDependence ? MAX_COLORS : 1;
        for (int row = 0; row < numRows; ++row) {
            value[row] = newValue;
        }
    };
    auto getDefaultValues = [&]() -> int const* {
        if (parameters._defaultValues) {
            return parameters._defaultValues;
        }
        return parameters._defaultValue ? &*parameters._defaultValue : nullptr;
    };

    int switcherPosX = 0;
    auto numRows = parameters._colorDependence && isExpanded ? MAX_COLORS : 1;
    for (int color = 0; color < numRows; ++color) {
        if (color == 0) {
            switcherPosX = toInt(ImGui::GetCursorPosX());
        } else {
            ImGui::SetCursorPosX(static_cast<float>(switcherPosX));
        }
        ImGui::PushID(color);

        if (parameters._colorDependence && isExpanded) {
            AlienGui::ColorField(parameters._customizationColors[color].toRgbColor(), 0);
            ImGui::SameLine();
        }

        auto width = parameters._width != 0.0f ? scale(parameters._width) : ImGui::GetContentRegionAvail().x;
        auto textWidth = parameters._colorDependence && isExpanded ? parameters._textWidth : color == 0 ? parameters._textWidth : 0.0f;
        auto textAndButtonWidth = scale(textWidth + buttonWidth * 2) + ImGui::GetStyle().FramePadding.x * 2;
        auto switcherWidth = width - textAndButtonWidth;

        std::string text = parameters._colorDependence && !isExpanded ? getCollapsedText() : getSwitcherValueText(value[color]);

        static char buffer[1024];
        StringHelper::copy(buffer, IM_ARRAYSIZE(buffer), text);

        ImGui::SetNextItemWidth(switcherWidth);
        ImGui::InputText("##switcher", buffer, IM_ARRAYSIZE(buffer), ImGuiInputTextFlags_ReadOnly);

        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() - ImGui::GetStyle().FramePadding.x);
        if (ImGui::Button(ICON_FA_CARET_LEFT, ImVec2(scale(buttonWidth), 0))) {
            if (parameters._colorDependence && !isExpanded) {
                auto minValue = value[0];
                for (int i = 1; i < MAX_COLORS; ++i) {
                    minValue = std::min(minValue, value[i]);
                }
                setAllSwitcherValues(minValue > 0 ? minValue - 1 : numValues - 1);
            } else {
                value[color] = value[color] > 0 ? value[color] - 1 : numValues - 1;
            }
            result = true;
        }

        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() - ImGui::GetStyle().FramePadding.x);
        if (ImGui::Button(ICON_FA_CARET_RIGHT, ImVec2(scale(buttonWidth), 0))) {
            if (parameters._colorDependence && !isExpanded) {
                auto maxValue = value[0];
                for (int i = 1; i < MAX_COLORS; ++i) {
                    maxValue = std::max(maxValue, value[i]);
                }
                setAllSwitcherValues(maxValue + 1 < numValues ? maxValue + 1 : 0);
            } else {
                value[color] = value[color] + 1 < numValues ? value[color] + 1 : 0;
            }
            result = true;
        }

        ImGui::PopID();

        if (color == 0) {
            ImGui::SameLine();
            if (auto defaultValues = getDefaultValues()) {
                auto equal = true;
                auto numDefaultRows = parameters._colorDependence ? MAX_COLORS : 1;
                for (int row = 0; row < numDefaultRows; ++row) {
                    if (value[row] != defaultValues[row]) {
                        equal = false;
                        break;
                    }
                }
                ImGui::BeginDisabled(equal);
                if (RevertButton(parameters._name)) {
                    for (int row = 0; row < numDefaultRows; ++row) {
                        value[row] = defaultValues[row];
                    }
                    result = true;
                }
                ImGui::EndDisabled();
                ImGui::SameLine();
            }

            if (enabled) {
                ImGui::EndDisabled();
            }
            if (parameters._readOnly) {
                ImGui::EndDisabled();
            }

            AlienGui::Text(TextParameters().text(parameters._name).highlightedSubString(parameters._highlightedSubString));

            if (parameters._tooltip) {
                AlienGui::HelpMarker(*parameters._tooltip);
            }

            if (parameters._readOnly) {
                ImGui::BeginDisabled();
            }
            if (enabled) {
                ImGui::BeginDisabled(!(*enabled));
            }
        }
    }

    if (enabled) {
        ImGui::EndDisabled();
    }
    if (parameters._readOnly) {
        ImGui::EndDisabled();
    }

    ImGui::PopID();
    return result;
}

bool AlienGui::ComboColor(ComboColorParameters const& parameters, int& value, bool* enabled)
{
    if (parameters._readOnly) {
        ImGui::BeginDisabled();
    }
    if (enabled) {
        ImGui::Checkbox(("##checkbox" + parameters._name).c_str(), enabled);
        ImGui::BeginDisabled(!(*enabled));
        ImGui::SameLine();
    }

    auto width = parameters._width != 0.0f ? scale(parameters._width) : ImGui::GetContentRegionAvail().x;
    auto textWidth = scale(parameters._textWidth);
    auto comboWidth = width - textWidth;
    auto colorFieldWidth1 = comboWidth - scale(25.0f);
    auto colorFieldWidth2 = comboWidth - scale(30.0f);

    const char* items[] = {"##1", "##2", "##3", "##4", "##5", "##6", "##7", "##8", "##9", "##10"};

    ImVec2 comboPos = ImGui::GetCursorScreenPos();

    ImGui::SetNextItemWidth(comboWidth);
    if (ImGui::BeginCombo(("##" + parameters._name).c_str(), "")) {
        for (int n = 0; n < MAX_COLORS; ++n) {
            bool isSelected = (value == n);

            if (ImGui::Selectable(items[n], isSelected)) {
                value = n;
            }
            ImGui::SameLine();
            ColorField(parameters._customizationColors[n].toRgbColor(), colorFieldWidth1, ImGui::GetTextLineHeight());
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();

    ImGuiStyle& style = ImGui::GetStyle();
    float h, s, v;
    AlienGui::ConvertRGBtoHSV(parameters._customizationColors[value].toRgbColor(), h, s, v);
    if (parameters._readOnly || (enabled && !(*enabled))) {
        s = 0;
        v = 0.2f;
    }
    ImGui::GetWindowDrawList()->AddRectFilled(
        ImVec2(comboPos.x + style.FramePadding.x, comboPos.y + style.FramePadding.y),
        ImVec2(comboPos.x + style.FramePadding.x + colorFieldWidth2, comboPos.y + style.FramePadding.y + ImGui::GetTextLineHeight()),
        ImColor::HSV(h, s, v));

    if (enabled) {
        ImGui::EndDisabled();
    }
    if (parameters._readOnly) {
        ImGui::EndDisabled();
    }
    AlienGui::Text(AlienGui::TextParameters().text(parameters._name));

    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    return true;
}

bool AlienGui::ComboOptionalColor(ComboColorParameters const& parameters, std::optional<int>& value)
{
    return optionalWidgetAdaptor(parameters, value, 0, &AlienGui::ComboColor);
}

void AlienGui::InputColorTransition(InputColorTransitionParameters const& parameters, int sourceColor, int& targetColor, int& transitionAge)
{
    // Source color field
    ImGui::PushID(sourceColor);
    AlienGui::ColorField(parameters._customizationColors[sourceColor].toRgbColor());
    ImGui::SameLine();

    // Combo for target color
    AlienGui::Text(AlienGui::TextParameters().text(ICON_FA_LONG_ARROW_ALT_RIGHT));
    ImGui::SameLine();
    ImGui::PushID("color");
    AlienGui::ComboColor(AlienGui::ComboColorParameters().width(70.0f).textWidth(0).customizationColors(parameters._customizationColors), targetColor);
    ImGui::PopID();

    // Slider for transition age
    ImGui::PushID(2);

    ImGui::SameLine();
    auto width = scale(parameters._textWidth);
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - width);
    std::string format = "%d";
    if (parameters._infinity && transitionAge == Infinity<int>::value) {
        format = "Infinity";
        transitionAge = parameters._max;
    }
    ImGui::SliderInt(
        ("##" + parameters._name).c_str(),
        &transitionAge,
        parameters._min,
        parameters._max,
        format.c_str(),
        parameters._logarithmic ? ImGuiSliderFlags_Logarithmic : 0);
    if (parameters._infinity && transitionAge == parameters._max) {
        format = "Infinity";
        transitionAge = Infinity<int>::value;
    }
    if (parameters._defaultTransitionAge && parameters._defaultTargetColor) {
        ImGui::SameLine();
        ImGui::BeginDisabled(transitionAge == *parameters._defaultTransitionAge && targetColor == *parameters._defaultTargetColor);
        if (RevertButton(parameters._name)) {
            transitionAge = *parameters._defaultTransitionAge;
            targetColor = *parameters._defaultTargetColor;
        }
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    AlienGui::Text(TextParameters().text(parameters._name.c_str()).highlightedSubString(parameters._highlightedSubString));

    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }
    ImGui::PopID();
    ImGui::PopID();
}

namespace
{
    auto constexpr PreviewLineHeight = 22.0f;
    auto constexpr PreviewIndent = 4.0f;
    auto constexpr PreviewSwatchWidth = 22.0f;
    auto constexpr PreviewSwatchHeight = 14.0f;

    class DigestionRulePreviewLine
    {
    public:
        DigestionRulePreviewLine(ImVec2 const& pos, ColorVector<FloatColorRGB> const& customizationColors, float width)
            : _pos(pos)
            , _customizationColors(customizationColors)
            , _width(width)
        {}

        void addText(std::string const& text, float spacing = 6.0f)
        {
            auto textWidth = ImGui::CalcTextSize(text.c_str()).x;
            if (isVisible(textWidth)) {
                ImGui::GetWindowDrawList()->AddText(
                    {_pos.x + _x, _pos.y + (scale(PreviewLineHeight) - ImGui::GetFontSize()) / 2}, ImGui::GetColorU32(ImGuiCol_Text), text.c_str());
            }
            _end = _x + textWidth;
            _x = _end + scale(spacing);
        }

        void addSwatch(int color)
        {
            if (isVisible(scale(PreviewSwatchWidth))) {
                float h, s, v;
                AlienGui::ConvertRGBtoHSV(_customizationColors[color].toRgbColor(), h, s, v);
                auto top = _pos.y + scale(PreviewLineHeight - PreviewSwatchHeight) / 2;
                ImGui::GetWindowDrawList()->AddRectFilled(
                    {_pos.x + _x, top}, {_pos.x + _x + scale(PreviewSwatchWidth), top + scale(PreviewSwatchHeight)}, ImColor::HSV(h, s, v));
            }
            _end = _x + scale(PreviewSwatchWidth);
            _x = _end + scale(6.0f);
        }

        void moveTo(float x) { _x = std::max(_x, x); }

        float getX() const { return _x; }
        float getEnd() const { return _end; }

    private:
        bool isVisible(float elementWidth) const { return _x + elementWidth <= _width; }

        ImVec2 _pos;
        ColorVector<FloatColorRGB> const& _customizationColors;
        float _width = 0;
        float _x = 0;
        float _end = 0;
    };

    void addDigestorAndReactants(DigestionRulePreviewLine& line, DigestionRule const& rule)
    {
        line.addSwatch(rule.digestorColor);
        line.addText("digests");
        line.addSwatch(rule.inputColor1);
        if (rule.inputColor2.enabled) {
            line.addText("+", 4.0f);
            line.addSwatch(rule.inputColor2.value);
        }
    }

    void addEfficiency(DigestionRulePreviewLine& line, DigestionRule const& rule)
    {
        line.addText("at " + StringHelper::format(rule.efficiency, 2), 8.0f);
    }

    void addByproduct(DigestionRulePreviewLine& line, DigestionRule const& rule)
    {
        line.addText("leaves");
        line.addSwatch(rule.byproductColor);
    }

    void processDigestionRulesPreview(ColorVector<FloatColorRGB> const& customizationColors, DigestionRules const& rules, float width)
    {
        auto origin = ImGui::GetCursorScreenPos();
        auto lineX = origin.x + scale(PreviewIndent);
        auto lineWidth = width - scale(PreviewIndent);
        auto lineHeight = scale(PreviewLineHeight);
        auto height = lineHeight * toFloat(std::max(1, rules.numRules));

        if (rules.numRules == 0) {
            DigestionRulePreviewLine({lineX, origin.y}, customizationColors, lineWidth).addText("No rules");
        }

        auto efficiencyPos = 0.0f;
        auto efficiencyWidth = 0.0f;
        for (auto const& rule : std::span(rules.rules, rules.numRules)) {
            DigestionRulePreviewLine reactantsLine({}, customizationColors, 0.0f);
            addDigestorAndReactants(reactantsLine, rule);
            efficiencyPos = std::max(efficiencyPos, reactantsLine.getX());

            DigestionRulePreviewLine efficiencyLine({}, customizationColors, 0.0f);
            addEfficiency(efficiencyLine, rule);
            efficiencyWidth = std::max(efficiencyWidth, efficiencyLine.getX());
        }
        DigestionRulePreviewLine byproductLine({}, customizationColors, 0.0f);
        addByproduct(byproductLine, DigestionRule());
        auto isByproductVisible = efficiencyPos + efficiencyWidth + byproductLine.getEnd() <= lineWidth;

        auto lineY = origin.y;
        for (auto const& rule : std::span(rules.rules, rules.numRules)) {
            DigestionRulePreviewLine line({lineX, lineY}, customizationColors, lineWidth);
            addDigestorAndReactants(line, rule);
            line.moveTo(efficiencyPos);
            addEfficiency(line, rule);
            if (rule.efficiency < 1.0f && isByproductVisible) {
                line.moveTo(efficiencyPos + efficiencyWidth);
                addByproduct(line, rule);
            }
            lineY += lineHeight;
        }

        ImGui::Dummy({width, height});
    }
}

void AlienGui::InputDigestionRules(InputDigestionRulesParameters const& parameters, DigestionRules& value, DigestionRulesDialog& dialog)
{
    ImGui::PushID(parameters._name.c_str());

    auto toggleButtonId = ImGui::GetID("expanded");
    auto isExpanded = _expandedColorControlIds.contains(toggleButtonId);
    if (Button(isExpanded ? ICON_FA_MINUS_SQUARE "##toggle" : ICON_FA_PLUS_SQUARE "##toggle")) {
        if (isExpanded) {
            _expandedColorControlIds.erase(toggleButtonId);
        } else {
            _expandedColorControlIds.insert(toggleButtonId);
        }
    }
    ImGui::SameLine();

    auto contentWidth = ImGui::GetContentRegionAvail().x - scale(parameters._textWidth);
    ImGui::BeginGroup();
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.5f, 0.5f));
    auto buttonText = "Edit (" + std::to_string(value.numRules) + (value.numRules == 1 ? " rule)" : " rules)") + "###edit";
    if (ImGui::Button(buttonText.c_str(), ImVec2(contentWidth, 0))) {
        dialog.open(parameters._name, parameters._customizationColors, value);
    }
    ImGui::PopStyleVar();
    if (isExpanded) {
        processDigestionRulesPreview(parameters._customizationColors, value, contentWidth);
    }
    ImGui::EndGroup();

    if (parameters._defaultValue) {
        ImGui::SameLine();
        ImGui::BeginDisabled(value == *parameters._defaultValue);
        if (RevertButton(parameters._name)) {
            value = *parameters._defaultValue;
        }
        ImGui::EndDisabled();
    }

    ImGui::SameLine();
    AlienGui::Text(TextParameters().text(parameters._name).highlightedSubString(parameters._highlightedSubString));
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    dialog.process(value);

    ImGui::PopID();
}

namespace
{
    void drawHatchedRectangle(float width)
    {
        if (width > NEAR_ZERO) {
            auto startPos = ImGui::GetCursorScreenPos();
            auto height = ImGui::GetFrameHeight();
            ImVec4 frameBgColor = ImGui::GetStyle().Colors[ImGuiCol_FrameBg];
            frameBgColor.w *= 0.6f;  // Make it half-transparent

            ImDrawList* drawList = ImGui::GetWindowDrawList();
            ImU32 bgCol = ImGui::GetColorU32(frameBgColor);
            float hatchSpacing = 6.0f;
            ImVec2 rectMin = startPos;
            ImVec2 rectMax = ImVec2(startPos.x + width, startPos.y + height);
            // Draw border
            drawList->AddRect(rectMin, rectMax, bgCol);
            // Draw hatching
            for (float x = rectMin.x - height; x < rectMax.x; x += hatchSpacing) {
                ImVec2 p1 = ImVec2(x, rectMin.y);
                ImVec2 p2 = ImVec2(x + height, rectMin.y + height);
                // Clip to rect
                if (p1.x < rectMin.x) {
                    float dy = rectMin.x - p1.x;
                    p1.x = rectMin.x;
                    p1.y += dy;
                }
                if (p2.x > rectMax.x) {
                    float dx = p2.x - rectMax.x;
                    p2.x = rectMax.x;
                    p2.y -= dx;
                }
                if (p1.y < rectMin.y)
                    p1.y = rectMin.y;
                if (p2.y > rectMax.y)
                    p2.y = rectMax.y;
                drawList->AddLine(p1, p2, bgCol, 1.0f);
            }
        }
    }

}

bool AlienGui::Checkbox(CheckboxParameters const& parameters, bool* value)
{
    ImGui::PushID(parameters._name.c_str());

    auto numColors = parameters._colorDependence ? MAX_COLORS : 1;

    // Color dependent button
    auto toggleButtonId = ImGui::GetID("expanded");
    auto isExpanded = _expandedColorControlIds.contains(toggleButtonId);
    if (parameters._colorDependence) {
        if (Button(isExpanded ? ICON_FA_MINUS_SQUARE "##toggle" : ICON_FA_PLUS_SQUARE "##toggle")) {
            if (isExpanded) {
                _expandedColorControlIds.erase(toggleButtonId);
            } else {
                _expandedColorControlIds.insert(toggleButtonId);
            }
            isExpanded = !isExpanded;
        }
        ImGui::SameLine();
    }

    // A collapsed color dependent control shows the value of all colors at once and therefore may be in a mixed state.
    auto mixed = parameters._colorDependence && !isExpanded && !std::all_of(value, value + numColors, [&](bool v) { return v == value[0]; });

    auto result = false;
    auto rowPosX = ImGui::GetCursorPosX();
    auto numRows = parameters._colorDependence && isExpanded ? MAX_COLORS : 1;
    for (int row = 0; row < numRows; ++row) {
        if (row > 0) {
            ImGui::SetCursorPosX(rowPosX);
        }
        ImGui::PushID(row);

        // Color field
        if (parameters._colorDependence && isExpanded) {
            AlienGui::ColorField(parameters._customizationColors[row].toRgbColor(), 0);
            ImGui::SameLine();
        }

        auto width = ImGui::GetContentRegionAvail().x - scale(parameters._textWidth) - scale(26.0f);
        drawHatchedRectangle(width);
        ImGui::Dummy(ImVec2(width - ImGui::GetStyle().FramePadding.x, 0));
        ImGui::SameLine();

        // Checkbox
        if (mixed) {
            ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, true);
        }
        auto rowValue = value[row];
        if (ImGui::Checkbox("##checkbox", &rowValue)) {
            if (parameters._colorDependence && !isExpanded) {
                std::fill(value, value + numColors, mixed ? true : rowValue);
            } else {
                value[row] = rowValue;
            }
            result = true;
        }
        if (mixed) {
            ImGui::PopItemFlag();
        }

        if (row == 0) {

            // Revert button
            if (parameters._defaultValue) {
                ImGui::SameLine();
                ImGui::BeginDisabled(std::equal(value, value + numColors, parameters._defaultValue));
                if (RevertButton(parameters._name)) {
                    std::copy(parameters._defaultValue, parameters._defaultValue + numColors, value);
                    result = true;
                }
                ImGui::EndDisabled();
            }

            // Label
            ImGui::SameLine();
            AlienGui::Text(TextParameters().text(parameters._name).highlightedSubString(parameters._highlightedSubString));

            // Tooltip
            if (parameters._tooltip) {
                AlienGui::HelpMarker(*parameters._tooltip);
            }
        }

        ImGui::PopID();
    }

    ImGui::PopID();
    return result;
}

bool AlienGui::MultiCheckboxes(MultiCheckboxesParameters const& parameters, bool& value1, bool& value2, bool& value3, bool& value4)
{
    ImGui::PushID(parameters._name.c_str());
    auto padding = ImGui::GetStyle().FramePadding.x;
    auto width = ImGui::GetContentRegionAvail().x - scale(parameters._textWidth) - scale(104.0f);

    drawHatchedRectangle(width);

    ImGui::Dummy(ImVec2(width - padding, 0));
    ImGui::SameLine();

    auto result = false;
    if (ImGui::Checkbox("###1", &value1)) {
        result |= true;
    }
    ImGui::SameLine();
    MoveTickLeft();
    if (ImGui::Checkbox("###2", &value2)) {
        result |= true;
    }
    ImGui::SameLine();
    MoveTickLeft();
    if (ImGui::Checkbox("###3", &value3)) {
        result |= true;
    }
    ImGui::SameLine();
    MoveTickLeft();
    if (ImGui::Checkbox("###4", &value4)) {
        result |= true;
    }

    ImGui::SameLine();
    AlienGui::Text(TextParameters().text(parameters._name.c_str()));
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    ImGui::PopID();
    return result;
}

bool AlienGui::ColorCheckboxes(ColorCheckboxesParameters const& parameters, int& value)
{
    ImGui::PushID(parameters._name.c_str());
    auto padding = ImGui::GetStyle().FramePadding.x;
    auto colorsPerRow = MAX_COLORS / 2;
    auto checkboxWidth = colorsPerRow * scale(26.0f);
    auto width = ImGui::GetContentRegionAvail().x - scale(parameters._textWidth) - checkboxWidth;

    auto result = false;

    // Row 1: hatched rect + 5 checkboxes + revert button + text
    drawHatchedRectangle(width);

    ImGui::Dummy(ImVec2(width - padding, 0));
    ImGui::SameLine();

    for (int i = 0; i < colorsPerRow; ++i) {
        bool checked = (value >> i) & 1;

        float h, s, v;
        AlienGui::ConvertRGBtoHSV(parameters._customizationColors[i].toRgbColor(), h, s, v);
        ImGui::PushStyleColor(ImGuiCol_CheckMark, (ImVec4)ImColor::HSV(h, s, v));
        if (ImGui::Checkbox(("###" + std::to_string(i)).c_str(), &checked)) {
            if (checked) {
                value |= (1 << i);
            } else {
                value &= ~(1 << i);
            }
            result = true;
        }
        ImGui::PopStyleColor();
        if (i < colorsPerRow - 1) {
            ImGui::SameLine();
            MoveTickLeft();
        }
    }

    ImGui::SameLine();
    AlienGui::Text(TextParameters().text(parameters._name.c_str()));
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    // Row 2: hatched rect + 5 checkboxes
    drawHatchedRectangle(width);

    ImGui::Dummy(ImVec2(width - padding, 0));
    ImGui::SameLine();

    for (int i = colorsPerRow; i < MAX_COLORS; ++i) {
        bool checked = (value >> i) & 1;

        float h, s, v;
        AlienGui::ConvertRGBtoHSV(parameters._customizationColors[i].toRgbColor(), h, s, v);
        ImGui::PushStyleColor(ImGuiCol_CheckMark, (ImVec4)ImColor::HSV(h, s, v));
        if (ImGui::Checkbox(("###" + std::to_string(i)).c_str(), &checked)) {
            if (checked) {
                value |= (1 << i);
            } else {
                value &= ~(1 << i);
            }
            result = true;
        }
        ImGui::PopStyleColor();
        if (i < MAX_COLORS - 1) {
            ImGui::SameLine();
            MoveTickLeft();
        }
    }

    ImGui::PopID();
    return result;
}

bool AlienGui::SelectableButton(SelectableButtonParameters const& parameters, bool& value)
{
    auto buttonColor = ImColor(ImGui::GetStyle().Colors[ImGuiCol_Button]);
    auto buttonColorHovered = ImColor(ImGui::GetStyle().Colors[ImGuiCol_ButtonHovered]);
    auto buttonColorActive = ImColor(ImGui::GetStyle().Colors[ImGuiCol_ButtonActive]);
    if (value) {
        buttonColor = buttonColorActive;
        buttonColorHovered = buttonColorActive;
    }

    ImGui::PushStyleColor(ImGuiCol_Button, (ImVec4)buttonColor);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, (ImVec4)buttonColorHovered);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, (ImVec4)buttonColorActive);
    auto result = ImGui::Button(parameters._name.c_str(), {scale(parameters._width), 0});
    if (parameters._tooltip.has_value()) {
        AlienGui::Tooltip(AlienGui::TooltipParameters().text(*parameters._tooltip));
    }
    if (result) {
        value = !value;
    }
    ImGui::PopStyleColor(3);

    return result;
}

namespace
{
    void hightlightSubstring(std::string const& label, std::string const& substring, ImVec2 const& refPos)
    {
        auto [beforeMatch, match] = StringHelper::decomposeCaseInsensitiveMatch(label, substring);
        if (!match.empty()) {
            auto prefixSize = ImGui::CalcTextSize(beforeMatch.c_str()).x;
            ImGui::GetWindowDrawList()->AddText(
                ImGui::GetFont(),
                ImGui::GetFontSize(),
                {refPos.x + prefixSize + 1, refPos.y + ImGui::GetStyle().FramePadding.y},
                ImGui::GetColorU32(ImGuiCol_Text),
                match.c_str());
            ImGui::GetWindowDrawList()->AddText(
                ImGui::GetFont(),
                ImGui::GetFontSize(),
                {refPos.x + prefixSize, refPos.y + ImGui::GetStyle().FramePadding.y + 1},
                ImGui::GetColorU32(ImGuiCol_Text),
                match.c_str());
        }
    }
}

namespace
{
    std::string truncateToAvailableWidth(std::string const& text)
    {
        auto availableWidth = ImGui::GetContentRegionAvail().x;
        auto firstLine = text.substr(0, text.find('\n'));
        if (firstLine.size() == text.size() && ImGui::CalcTextSize(firstLine.c_str()).x <= availableWidth) {
            return firstLine;
        }

        auto isCharBoundary = [&](size_t length) { return length == firstLine.size() || (static_cast<unsigned char>(firstLine.at(length)) & 0xc0) != 0x80; };
        auto fitsWithEllipsis = [&](size_t length) { return ImGui::CalcTextSize((firstLine.substr(0, length) + "...").c_str()).x <= availableWidth; };

        auto fittingLength = size_t{0};
        auto exceedingLength = firstLine.size() + 1;
        while (true) {
            auto length = fittingLength + (exceedingLength - fittingLength) / 2;
            while (length > fittingLength && !isCharBoundary(length)) {
                --length;
            }
            if (length == fittingLength) {
                length = fittingLength + 1;
                while (length < firstLine.size() && !isCharBoundary(length)) {
                    ++length;
                }
                if (length >= exceedingLength) {
                    break;
                }
            }
            if (fitsWithEllipsis(length)) {
                fittingLength = length;
            } else {
                exceedingLength = length;
            }
        }
        return firstLine.substr(0, fittingLength) + "...";
    }
}

bool AlienGui::ChoiceBar(ChoiceBarParameters const& parameters, int& value)
{
    auto drawList = ImGui::GetWindowDrawList();
    auto pos = ImGui::GetCursorScreenPos();
    auto width = ImGui::GetContentRegionAvail().x;
    auto height = scale(parameters._height);
    auto rounding = scale(ChoiceBarRounding);
    auto inset = scale(ChoiceBarInset);
    drawList->AddRectFilled(pos, {pos.x + width, pos.y + height}, ImGui::GetColorU32(ImGuiCol_FrameBg), rounding);

    // The segments are equally wide. If a label does not fit, each segment gets the width of its label and an equal share of the rest.
    auto numSegments = toFloat(std::max(size_t(1), parameters._values.size()));
    auto equalWidth = width / numSegments;
    auto totalLabelWidth = 0.0f;
    auto maxLabelWidth = 0.0f;
    for (auto const& label : parameters._values) {
        auto labelWidth = ImGui::CalcTextSize(label.c_str()).x;
        totalLabelWidth += labelWidth;
        maxLabelWidth = std::max(maxLabelWidth, labelWidth);
    }
    auto followsLabels = maxLabelWidth + scale(ChoiceBarMinLabelMargin) * 2 > equalWidth && totalLabelWidth < width;
    auto labelMargin = (width - totalLabelWidth) / numSegments;

    auto result = false;
    for (auto const& [index, label] : parameters._values | std::views::enumerate) {
        if (index != 0) {
            ImGui::SameLine(0, 0);
        }
        auto textSize = ImGui::CalcTextSize(label.c_str());
        auto segmentWidth = followsLabels ? textSize.x + labelMargin : equalWidth;
        auto segmentPos = ImGui::GetCursorScreenPos();
        ImGui::PushID(toInt(index));
        if (ImGui::InvisibleButton("##segment", {segmentWidth, height}) && value != toInt(index)) {
            value = toInt(index);
            result = true;
        }
        auto hovered = ImGui::IsItemHovered();
        ImGui::PopID();

        auto selected = value == toInt(index);
        auto segmentMin = ImVec2{segmentPos.x + inset, segmentPos.y + inset};
        auto segmentMax = ImVec2{segmentPos.x + segmentWidth - inset, segmentPos.y + height - inset};
        if (selected) {
            drawList->AddRectFilled(segmentMin, segmentMax, Const::AccentDeepColor, rounding - inset);
            drawList->AddRect(segmentMin, segmentMax, Const::AccentLineColor, rounding - inset);
        } else if (hovered) {
            drawList->AddRectFilled(segmentMin, segmentMax, ImGui::GetColorU32(ImGuiCol_FrameBgHovered), rounding - inset);
        }
        drawList->AddText(
            {segmentPos.x + (segmentWidth - textSize.x) / 2, segmentPos.y + (height - textSize.y) / 2},
            selected ? Const::TextStrongColor : Const::TextDimColor,
            label.c_str());
    }
    return result;
}

void AlienGui::Text(TextParameters const& parameters)
{
    // Apply style
    bool fontPushed = false;
    bool colorPushed = false;

    switch (parameters._style) {
    case TextStyle::Bold:
        ImGui::PushFont(StyleService::get().getSmallBoldFont());
        fontPushed = true;
        break;
    case TextStyle::Monospace:
        ImGui::PushFont(StyleService::get().getMonospaceMediumFont());
        ImGui::PushStyleColor(ImGuiCol_Text, (ImVec4)Const::MonospaceColor);
        fontPushed = true;
        colorPushed = true;
        break;
    case TextStyle::Decent:
        ImGui::PushStyleColor(ImGuiCol_Text, Const::TextDecentColor.Value);
        colorPushed = true;
        break;
    case TextStyle::Normal:
    default:
        break;
    }

    auto text = parameters._truncate ? truncateToAvailableWidth(parameters._text) : parameters._text;

    if (parameters._rightAligned) {
        auto offset = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x;
        if (offset > 0.0f) {
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + offset);
        }
    }

    auto refPos = ImGui::GetCursorScreenPos();

    ImGui::TextUnformatted(text.c_str());

    if (parameters._highlightedSubString.has_value()) {
        hightlightSubstring(text, parameters._highlightedSubString.value(), refPos);
    }

    // Pop style
    if (colorPushed) {
        ImGui::PopStyleColor();
    }
    if (fontPushed) {
        ImGui::PopFont();
    }

    if (text != parameters._text) {
        Tooltip(TooltipParameters().text(parameters._text).delay(false));
    }
}

void AlienGui::Text(std::string const& text)
{
    Text(TextParameters().text(text));
}

void AlienGui::Timestamp(std::chrono::system_clock::time_point const& timePoint)
{
    ImGui::PushStyleColor(ImGuiCol_Text, Const::TextFaintColor.Value);
    Text(StringHelper::formatDate(timePoint));
    ImGui::PopStyleColor();

    ImGui::SameLine(0, ImGui::CalcTextSize(" ").x);
    ImGui::PushStyleColor(ImGuiCol_Text, Const::TextDimColor.Value);
    Text(StringHelper::formatTimeOfDay(timePoint));
    ImGui::PopStyleColor();
}

void AlienGui::AddTextWithSubpixelAccuracy(
    ImDrawList* drawList,
    ImFont* font,
    float fontSize,
    ImVec2 const& pos,
    ImU32 color,
    char const* textBegin,
    char const* textEnd)
{
    // Validate inputs
    if (!drawList || !font || fontSize <= 0.0f)
        return;

    if (!textEnd)
        textEnd = textBegin + strlen(textBegin);

    if (textBegin == textEnd)
        return;

    // Use the fractional position directly without truncation
    float x = pos.x;
    float y = pos.y;

    float const scale = fontSize / font->FontSize;

    // Constants for glyph rendering: 2 triangles (6 indices) and 4 vertices (quad corners)
    constexpr int IndicesPerGlyph = 6;
    constexpr int VerticesPerGlyph = 4;

    // Manually render each glyph while preserving subpixel positions
    drawList->PushTextureID(font->ContainerAtlas->TexID);

    for (char const* s = textBegin; s < textEnd;) {
        unsigned int c = (unsigned int)(unsigned char)*s;
        if (c < 0x80) {
            s += 1;
        } else {
            s += ImTextCharFromUtf8(&c, s, textEnd);
            if (c == 0)
                break;
        }

        ImFontGlyph const* glyph = font->FindGlyph((ImWchar)c);
        if (!glyph)
            continue;

        if (glyph->Visible) {
            // Calculate vertex positions with subpixel accuracy (no truncation)
            float x1 = x + glyph->X0 * scale;
            float y1 = y + glyph->Y0 * scale;
            float x2 = x + glyph->X1 * scale;
            float y2 = y + glyph->Y1 * scale;

            drawList->PrimReserve(IndicesPerGlyph, VerticesPerGlyph);
            drawList->PrimRectUV(ImVec2(x1, y1), ImVec2(x2, y2), ImVec2(glyph->U0, glyph->V0), ImVec2(glyph->U1, glyph->V1), color);
        }

        x += glyph->AdvanceX * scale;
    }

    drawList->PopTextureID();
}

void AlienGui::BeginMenuBar()
{
    _menuBarVisible = ImGui::BeginMainMenuBar();
}

void AlienGui::BeginMenu(std::string const& text, bool& toggled, float focus)
{
    if (!_menuBarVisible) {
        return;
    }
    _menuButtonToggled = &toggled;
    _menuButtonToToggle = false;

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 7);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 2);
    const auto active = toggled;
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, (ImVec4)Const::MenuButtonActiveColor);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, (ImVec4)Const::MenuButtonHoveredColor);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, (ImVec4)Const::MenuButtonHoveredColor);
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, (ImVec4)Const::MenuButtonColor);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, (ImVec4)Const::MenuButtonColor);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, (ImVec4)Const::MenuButtonColor);
    }

    auto pos = ImGui::GetCursorPos();
    if (AlienGui::Button(text.c_str())) {
        toggled = !toggled;
    }
    if (ImGui::IsItemHovered()) {
        toggled = true;
    }
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(2);

    if (!ImGui::GetIO().WantCaptureMouse && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        toggled = false;
    }

    if (toggled) {
        bool open = true;
        ImVec2 buttonPos{pos.x, pos.y};
        ImVec2 buttonSize = ImGui::GetItemRectSize();

        auto height = ImGui::GetWindowHeight();
        ImVec2 windowPos{pos.x, pos.y + height};
        ImGui::SetNextWindowPos(windowPos);
        if (focus) {
            ImGui::SetNextWindowFocus();
        }
        if (ImGui::Begin((text + "##1").c_str(), &open, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize)) {

            auto mousePos = ImGui::GetMousePos();
            auto windowSize = ImGui::GetWindowSize();
            if (/*ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||*/
                ((mousePos.x < windowPos.x || mousePos.y < windowPos.y || mousePos.x > windowPos.x + windowSize.x || mousePos.y > windowPos.y + windowSize.y)
                 && (mousePos.x < buttonPos.x || mousePos.y < buttonPos.y || mousePos.x > buttonPos.x + buttonSize.x
                     || mousePos.y > buttonPos.y + buttonSize.y))) {
                EndMenu();
                toggled = false;
            }
        } else {
            toggled = false;
        }
    }
}

void AlienGui::MenuItem(MenuItemParameters const& parameters, std::function<void()> const& action)
{
    if (_menuBarVisible && !parameters._shortcutOnly) {
        std::vector<std::string> keyStringParts;
        if (parameters._keyCtrl) {
            keyStringParts.emplace_back("CTRL");
        }
        if (parameters._keyAlt) {
            keyStringParts.emplace_back("ALT");
        }
        if (*_menuButtonToggled) {
            if (parameters._disabled) {
                ImGui::BeginDisabled();
            }
            if (parameters._key.has_value()) {
                if (*parameters._key >= ImGuiKey_0 && *parameters._key <= ImGuiKey_Z) {
                    static std::vector<std::string> const keyMap = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F", "G", "H",
                                                                    "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"};
                    keyStringParts.emplace_back(keyMap.at(*parameters._key - ImGuiKey_0));
                }
                if (*parameters._key >= ImGuiKey_F1 && *parameters._key <= ImGuiKey_F12) {
                    keyStringParts.emplace_back("F" + std::to_string(*parameters._key - ImGuiKey_F1 + 1));
                }
                if (*parameters._key == ImGuiKey_Space) {
                    keyStringParts.emplace_back("Space");
                }
                if (*parameters._key == ImGuiKey_Escape) {
                    keyStringParts.emplace_back("Esc");
                }
                if (*parameters._key == ImGuiKey_Delete) {
                    keyStringParts.emplace_back("Delete");
                }
            }
            auto keyString = boost::join(keyStringParts, "+");
            if (ImGui::MenuItem(parameters._name.c_str(), keyString.c_str(), parameters._selected)) {
                action();
                if (parameters._closeMenuWhenItemClicked) {
                    _menuButtonToToggle = true;
                }
            }
            if (parameters._disabled) {
                ImGui::EndDisabled();
            }
        }
    }
    if (!parameters._keyAlt && !parameters._keyCtrl && parameters._key == ImGuiKey_0) {
        return;
    }
    auto const& io = ImGui::GetIO();
    if (parameters._key.has_value() && !parameters._disabled && !io.WantCaptureKeyboard && io.KeyCtrl == parameters._keyCtrl && io.KeyAlt == parameters._keyAlt
        && ImGui::IsKeyPressed(*parameters._key, *parameters._key != ImGuiKey_Escape)) {
        action();
    }
}

void AlienGui::MenuSeparator()
{
    if (_menuBarVisible && *_menuButtonToggled) {
        ImGui::Separator();
    }
}

void AlienGui::EndMenu()
{
    if (!_menuBarVisible) {
        return;
    }
    if (*_menuButtonToggled) {
        ImGui::End();
    }
    if (_menuButtonToToggle) {
        *_menuButtonToggled = !*_menuButtonToggled;
    }
}

void AlienGui::MenuShutdownButton(std::function<void()> const& action)
{
    if (!_menuBarVisible) {
        return;
    }
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 7);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 2);
    ImGui::PushStyleColor(ImGuiCol_Button, (ImVec4)Const::ImportantButtonColor);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, (ImVec4)Const::ImportantButtonHoveredColor);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, (ImVec4)Const::ImportantButtonActiveColor);
    if (ImGui::Button(ICON_FA_POWER_OFF)) {
        action();
    }
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(2);
}

void AlienGui::EndMenuBar()
{
    if (_menuBarVisible) {
        ImGui::EndMainMenuBar();
    }
}

bool AlienGui::IsMenuBarVisible()
{
    return _menuBarVisible;
}

void AlienGui::ColorButton(ColorButtonParameters const& parameters, FloatColorRGB& color, bool* enabled)
{
    static FloatColorRGB backupColor;
    static LayerColorPalette layerColorPalette;

    auto savedPalette = layerColorPalette.getReference();

    ImVec4 imGuiColor = ImColor(color.r, color.g, color.b);
    ImVec4 imGuiBackupColor = ImColor(backupColor.r, backupColor.g, backupColor.b);
    ImVec4 imGuiSavedPalette[32];
    for (int i = 0; i < IM_ARRAYSIZE(imGuiSavedPalette); ++i) {
        imGuiSavedPalette[i].x = savedPalette[i].r;
        imGuiSavedPalette[i].y = savedPalette[i].g;
        imGuiSavedPalette[i].z = savedPalette[i].b;
        imGuiSavedPalette[i].w = 1.0f;
    }

    if (enabled) {
        ImGui::Checkbox(("##checkbox" + parameters._name).c_str(), enabled);
        ImGui::BeginDisabled(!(*enabled));
        ImGui::SameLine();
    }
    bool openColorPicker = ImGui::ColorButton(
        ("##" + parameters._name).c_str(),
        imGuiColor,
        ImGuiColorEditFlags_NoBorder,
        {ImGui::GetContentRegionAvail().x - StyleService::get().scale(parameters._textWidth), 0});
    if (enabled) {
        ImGui::EndDisabled();
    }
    if (openColorPicker) {
        ImGui::OpenPopup("colorpicker");
        imGuiBackupColor = imGuiColor;
    }
    if (ImGui::BeginPopup("colorpicker")) {
        ImGui::Text("Please choose a color");
        ImGui::Separator();
        ImGui::ColorPicker4("##picker", (float*)&imGuiColor, ImGuiColorEditFlags_NoSidePreview | ImGuiColorEditFlags_NoSmallPreview);
        ImGui::SameLine();

        ImGui::BeginGroup();  // Lock X position
        ImGui::Text("Current");
        ImGui::ColorButton("##current", imGuiColor, ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_AlphaPreviewHalf, ImVec2(60, 40));
        ImGui::Text("Previous");
        if (ImGui::ColorButton("##previous", imGuiBackupColor, ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_AlphaPreviewHalf, ImVec2(60, 40))) {
            imGuiColor = imGuiBackupColor;
        }
        ImGui::Separator();
        ImGui::Text("Palette");
        for (int n = 0; n < IM_ARRAYSIZE(imGuiSavedPalette); n++) {
            ImGui::PushID(n);
            if ((n % 8) != 0)
                ImGui::SameLine(0.0f, ImGui::GetStyle().ItemSpacing.y);

            ImGuiColorEditFlags paletteButtonFlags = ImGuiColorEditFlags_NoAlpha | ImGuiColorEditFlags_NoPicker | ImGuiColorEditFlags_NoTooltip;
            if (ImGui::ColorButton("##palette", imGuiSavedPalette[n], paletteButtonFlags, ImVec2(20, 20)))
                imGuiColor = ImVec4(imGuiSavedPalette[n].x, imGuiSavedPalette[n].y, imGuiSavedPalette[n].z,
                                    imGuiColor.w);  // Preserve alpha!

            // Allow user to drop colors into each palette entry. Note that ColorButton() is already a
            // drag source by default, unless specifying the ImGuiColorEditFlags_NoDragDrop flag.
            if (ImGui::BeginDragDropTarget()) {
                if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(IMGUI_PAYLOAD_TYPE_COLOR_3F))
                    memcpy((float*)&imGuiSavedPalette[n], payload->Data, sizeof(float) * 3);
                if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(IMGUI_PAYLOAD_TYPE_COLOR_4F))
                    memcpy((float*)&imGuiSavedPalette[n], payload->Data, sizeof(float) * 4);
                ImGui::EndDragDropTarget();
            }

            ImGui::PopID();
        }
        ImGui::EndGroup();
        ImGui::EndPopup();
    }
    color.r = ImColor(imGuiColor).Value.x;
    color.g = ImColor(imGuiColor).Value.y;
    color.b = ImColor(imGuiColor).Value.z;
    backupColor.r = ImColor(imGuiBackupColor).Value.x;
    backupColor.g = ImColor(imGuiBackupColor).Value.y;
    backupColor.b = ImColor(imGuiBackupColor).Value.z;
    for (int i = 0; i < IM_ARRAYSIZE(imGuiSavedPalette); ++i) {
        savedPalette[i].r = ImColor(imGuiSavedPalette[i]).Value.x;
        savedPalette[i].g = ImColor(imGuiSavedPalette[i]).Value.y;
        savedPalette[i].b = ImColor(imGuiSavedPalette[i]).Value.z;
    }

    ImGui::SameLine();
    if (parameters._defaultValue) {
        auto hasDefaultEnabledValue = enabled && parameters._defaultEnabledValue;
        auto equalEnabledValue = !hasDefaultEnabledValue || *parameters._defaultEnabledValue == *enabled;
        ImGui::BeginDisabled(color == *parameters._defaultValue && equalEnabledValue);
        if (RevertButton(parameters._name)) {
            color = *parameters._defaultValue;
            if (hasDefaultEnabledValue) {
                *enabled = *parameters._defaultEnabledValue;
            }
        }
        ImGui::EndDisabled();
    }
    ImGui::SameLine();
    AlienGui::Text(TextParameters().text(parameters._name.c_str()).highlightedSubString(parameters._highlightedSubString));
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }
}

void AlienGui::ColorVectorButtons(ColorVectorButtonsParameters const& parameters, FloatColorRGB* colors)
{
    ImGui::PushID(parameters._name.c_str());

    auto textWidth = scale(parameters._textWidth);
    auto controlWidth = ImGui::GetContentRegionAvail().x - textWidth;
    auto buttonSpacing = ImGui::GetStyle().ItemSpacing.x;
    auto buttonWidth = std::max(1.0f, (controlWidth - buttonSpacing * (MAX_COLORS - 1)) / MAX_COLORS);

    ImGui::BeginGroup();
    for (int color = 0; color < MAX_COLORS; ++color) {
        ImGui::PushID(color);
        colorButton(colors[color], color, buttonWidth);
        if (color < MAX_COLORS - 1) {
            ImGui::SameLine();
        }
        ImGui::PopID();
    }
    ImGui::EndGroup();

    ImGui::SameLine();
    if (parameters._defaultValue) {
        ImGui::BeginDisabled(isColorVectorDefault(colors, *parameters._defaultValue));
        if (RevertButton(parameters._name)) {
            copyColorVector(colors, *parameters._defaultValue);
        }
        ImGui::EndDisabled();
    }

    ImGui::SameLine();
    Text(TextParameters().text(parameters._name.c_str()).highlightedSubString(parameters._highlightedSubString));

    if (parameters._builtinDefaultValue) {
        ImGui::SameLine();
        ImGui::BeginDisabled(isColorVectorDefault(colors, *parameters._builtinDefaultValue));
        if (ImGui::Button(("Default##" + parameters._name).c_str())) {
            copyColorVector(colors, *parameters._builtinDefaultValue);
        }
        ImGui::EndDisabled();
    }

    if (parameters._tooltip) {
        HelpMarker(*parameters._tooltip);
    }

    ImGui::PopID();
}

void AlienGui::MoveTickLeft()
{
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() - ImGui::GetStyle().FramePadding.x);
}

void AlienGui::MoveTickUp()
{
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y);
}

void AlienGui::Separator()
{
    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Spacing();
}

void AlienGui::MovableHorizontalSeparator(MovableHorizontalSeparatorParameters const& parameters, float& height)
{
    ImGui::PushStyleColor(ImGuiCol_Button, Const::MovableSeparatorColor.Value);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, Const::MovableSeparatorHoveredColor.Value);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Const::MovableSeparatorActiveColor.Value);
    ImGui::Button("###MovableHorizontalSeparator", ImVec2(-1, scale(5.0f)));
    ImGui::PopStyleColor(3);
    if (ImGui::IsItemActive()) {
        if (parameters._additive) {
            height += ImGui::GetIO().MouseDelta.y;
        } else {
            height -= ImGui::GetIO().MouseDelta.y;
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
    }
}

void AlienGui::MovableVerticalSeparator(MovableVerticalSeparatorParameters const& parameters, float& width)
{
    ImGui::PushStyleColor(ImGuiCol_Button, Const::MovableSeparatorColor.Value);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, Const::MovableSeparatorHoveredColor.Value);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Const::MovableSeparatorActiveColor.Value);
    ImGui::Button("###MovableVerticalSeparator", ImVec2(scale(5.0f), ImGui::GetContentRegionAvail().y - scale(parameters._bottomSpace)));
    ImGui::PopStyleColor(3);
    if (ImGui::IsItemActive()) {
        if (parameters._additive) {
            width += ImGui::GetIO().MouseDelta.x;
        } else {
            width -= ImGui::GetIO().MouseDelta.x;
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
    }
}

namespace
{
    // Draws the expand button at the right end of the given header rectangle without moving the cursor
    bool drawExpandButton(ImVec2 const& headerMin, ImVec2 const& headerMax, float rightMargin)
    {
        auto savedCursorPos = ImGui::GetCursorScreenPos();
        auto iconSize = ImGui::GetFontSize();
        auto iconPos = RealVector2D{headerMax.x - iconSize - rightMargin, headerMin.y + (headerMax.y - headerMin.y - iconSize) * 0.5f};

        auto result = AlienGui::MaximizeButton(iconPos, iconSize, false);
        AlienGui::Tooltip(AlienGui::TooltipParameters().text("Open in a separate window"));

        ImGui::SetCursorScreenPos(savedCursorPos);
        return result;
    }

    void drawGroupHeaderBackground(ImDrawList* drawList, ImVec2 const& upperLeft, ImVec2 const& lowerRight, ImColor const& color, bool withAccentBar)
    {
        auto const& style = ImGui::GetStyle();
        drawList->AddRectFilled(upperLeft, lowerRight, color, style.FrameRounding);
        if (withAccentBar) {
            drawList->AddRectFilled(
                upperLeft,
                ImVec2(upperLeft.x + scale(GroupAccentBarWidth), lowerRight.y),
                Const::GroupAccentBarColor,
                style.FrameRounding,
                ImDrawFlags_RoundCornersLeft);
        }
    }
}

bool AlienGui::Group(GroupParameters const& parameters)
{
    auto drawList = ImGui::GetWindowDrawList();
    auto style = ImGui::GetStyle();

    ImGui::Spacing();

    auto scrollOffset = ImGui::GetScrollX();    // The header remains in place if the window is scrolled horizontally

    auto cursorPos = ImGui::GetCursorScreenPos();
    cursorPos.x += scrollOffset;
    auto groupWidth = ImGui::GetContentRegionAvail().x;
    auto color = parameters._highlighted ? Const::GroupHighColor : Const::GroupDefaultColor;
    auto upperLeft = ImVec2(cursorPos.x, cursorPos.y - style.FramePadding.y);
    auto lowerRight = ImVec2(cursorPos.x + groupWidth, cursorPos.y + ImGui::GetTextLineHeight() + style.FramePadding.y);
    drawGroupHeaderBackground(drawList, upperLeft, lowerRight, color, parameters._highlighted);

    // Accent bar marking the primary section of a panel
    auto textIndent = scale(GroupTextIndent);
    if (parameters._highlighted) {
        textIndent += scale(GroupAccentBarWidth);
    }

    auto contentMaxPosX = ImGui::GetCurrentWindow()->DC.CursorMaxPos.x;

    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + scrollOffset + textIndent);
    ImGui::PushStyleColor(ImGuiCol_Text, parameters._highlighted ? Const::GroupHighTextColor.Value : Const::GroupTextColor.Value);
    ImGui::TextUnformatted(parameters._text.c_str());
    ImGui::PopStyleColor();
    if (parameters._tooltip.has_value()) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    auto result = false;
    if (parameters._expandButton) {
        ImGui::PushID(parameters._text.c_str());
        result = drawExpandButton(cursorPos, ImVec2(cursorPos.x + groupWidth, cursorPos.y + ImGui::GetTextLineHeight()), style.FramePadding.x);
        ImGui::PopID();
    }

    // The shifted header must not enlarge the scrollable area
    if (scrollOffset > 0) {
        ImGui::GetCurrentWindow()->DC.CursorMaxPos.x = contentMaxPosX;
    }

    ImGui::Spacing();
    ImGui::Spacing();

    return result;
}

void AlienGui::ListBox(ListBoxParameters const& parameters)
{
    auto drawList = ImGui::GetWindowDrawList();
    auto style = ImGui::GetStyle();

    auto cursorPos = ImGui::GetCursorScreenPos();
    auto lineHeight = ImGui::GetTextLineHeight();
    auto padding = style.FramePadding;

    // Calculate height based on items or use provided height
    float boxHeight;
    if (parameters._height > 0) {
        boxHeight = scale(parameters._height);
    } else {
        // Auto-size: one line per item plus padding
        auto numItems = parameters._items.empty() ? 1 : parameters._items.size();
        boxHeight = (lineHeight + padding.y * 2 - scale(1.0f)) * numItems;
    }

    // Calculate width
    float width;
    if (parameters._width > 0) {
        width = scale(parameters._width);
    } else {
        width = ImGui::GetContentRegionAvail().x;
    }

    // Use ImGui's FrameBg color to match read-only text fields
    auto bgColor = ImGui::GetColorU32(ImGuiCol_FrameBg);
    auto borderColor = ImGui::GetColorU32(ImGuiCol_Border);

    // Draw background
    drawList->AddRectFilled(ImVec2(cursorPos.x, cursorPos.y), ImVec2(cursorPos.x + width, cursorPos.y + boxHeight), bgColor, style.FrameRounding);

    // Draw frame border
    drawList->AddRect(ImVec2(cursorPos.x, cursorPos.y), ImVec2(cursorPos.x + width, cursorPos.y + boxHeight), borderColor, style.FrameRounding, 0, 1.0f);

    // Draw items with disabled text color to match read-only fields, clipped to the box (no scrollbar)
    ImGui::SetCursorScreenPos(cursorPos);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0, 0, 0, 0));
    ImGui::BeginChild("##listBox", ImVec2(width, boxHeight), false, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::SetCursorPos(padding);

    ImGui::BeginDisabled();  // This applies the disabled text color
    ImGui::BeginGroup();
    if (parameters._items.empty()) {
        ImGui::TextUnformatted("None");
    } else {
        for (auto const& item : parameters._items) {
            ImGui::TextUnformatted(item.c_str());
        }
    }
    ImGui::EndGroup();
    ImGui::EndDisabled();

    ImGui::EndChild();
    ImGui::PopStyleColor();

    // Move cursor to end of the box (right side), keeping same Y position for same-line layout
    ImGui::SetCursorScreenPos(ImVec2(cursorPos.x + width, cursorPos.y));

    // Create an invisible item with the box height to reserve vertical space
    ImGui::Dummy(ImVec2(0, boxHeight));
}

namespace
{
    auto constexpr ToolbarButtonSize = 40.0f;
    auto constexpr ToolbarButtonRounding = 9.0f;
    auto constexpr ToolbarItemSpacing = 2.0f;
    auto constexpr ToolbarGroupPadding = 3.0f;
    auto constexpr ToolbarGroupRounding = 12.0f;
    auto constexpr ToolbarGroupSpacing = 10.0f;
    auto constexpr ToolbarSelectionBarInset = 11.0f;
    auto constexpr ToolbarSelectionBarBottom = 5.0f;
    auto constexpr ToolbarSelectionBarHeight = 2.0f;
    auto constexpr ToolbarOverflowSize = 28.0f;
    auto constexpr ToolbarOverflowIconSize = 15.0f;
    auto constexpr ToolbarOverflowSpacing = 10.0f;
    auto constexpr ToolbarMenuSpacing = 4.0f;
    auto constexpr ToolbarMenuRowHeight = 34.0f;
    auto constexpr ToolbarMenuIconSize = 18.0f;
    auto constexpr ToolbarMenuIconOffset = 12.0f;
    auto constexpr ToolbarMenuTextOffset = 44.0f;
    auto constexpr ToolbarMenuRightPadding = 24.0f;
    auto constexpr FloatingCardRounding = 12.0f;

    float calcToolbarWidth(std::vector<AlienGui::ToolbarItem> const& items, int numItems)
    {
        auto result = 0.0f;
        auto numButtonsInGroup = 0;
        auto numGroups = 0;
        auto closeGroup = [&] {
            if (numButtonsInGroup == 0) {
                return;
            }
            if (numGroups > 0) {
                result += scale(ToolbarGroupSpacing);
            }
            result += toFloat(numButtonsInGroup) * scale(ToolbarButtonSize) + toFloat(numButtonsInGroup - 1) * scale(ToolbarItemSpacing)
                + 2 * scale(ToolbarGroupPadding);
            ++numGroups;
            numButtonsInGroup = 0;
        };
        for (auto const& [index, item] : items | boost::adaptors::indexed(0)) {
            if (index >= numItems) {
                break;
            }
            if (item._isSeparator) {
                closeGroup();
            } else {
                ++numButtonsInGroup;
            }
        }
        closeGroup();
        return result;
    }

    int calcToolbarSplitIndex(std::vector<AlienGui::ToolbarItem> const& items, float availableWidth)
    {
        auto numItems = toInt(items.size());
        if (calcToolbarWidth(items, numItems) <= availableWidth) {
            return numItems;
        }
        auto budget = availableWidth - scale(ToolbarOverflowSize) - scale(ToolbarOverflowSpacing);
        auto result = 0;
        for (auto numVisibleItems : std::views::iota(1, numItems + 1)) {
            if (calcToolbarWidth(items, numVisibleItems) > budget) {
                break;
            }
            result = numVisibleItems;
        }
        return result;
    }

    std::vector<std::vector<int>> calcToolbarGroups(std::vector<AlienGui::ToolbarItem> const& items, int numItems)
    {
        std::vector<std::vector<int>> result;
        for (auto const& [index, item] : items | boost::adaptors::indexed(0)) {
            if (index >= numItems) {
                break;
            }
            if (item._isSeparator) {
                if (!result.empty() && !result.back().empty()) {
                    result.emplace_back();
                }
            } else {
                if (result.empty()) {
                    result.emplace_back();
                }
                result.back().emplace_back(toInt(index));
            }
        }
        if (!result.empty() && result.back().empty()) {
            result.pop_back();
        }
        return result;
    }

    void processToolbarButton(AlienGui::ToolbarItemParameters const& parameters, ImVec2 const& pos, std::function<void()>& pendingAction)
    {
        auto size = scale(ToolbarButtonSize);
        auto drawList = ImGui::GetWindowDrawList();

        ImGui::SetCursorScreenPos(pos);
        ImGui::BeginDisabled(parameters._disabled);
        auto clicked = ImGui::InvisibleButton("##button", {size, size});
        auto hovered = ImGui::IsItemHovered();
        ImGui::EndDisabled();

        if (parameters._selected) {
            drawList->AddRectFilled(pos, {pos.x + size, pos.y + size}, Const::ToolbarButtonSelectedColor, scale(ToolbarButtonRounding));
        } else if (hovered) {
            drawList->AddRectFilled(pos, {pos.x + size, pos.y + size}, Const::ToolbarButtonHoveredColor, scale(ToolbarButtonRounding));
        }

        auto iconColor = parameters._disabled ? Const::ToolbarButtonDisabledTextColor
            : parameters._selected            ? Const::ToolbarButtonSelectedTextColor
                                              : Const::ToolbarButtonTextColor;
        ImGui::PushFont(StyleService::get().getIconFont());
        auto iconSize = ImGui::CalcTextSize(parameters._icon.c_str());
        drawList->AddText({pos.x + (size - iconSize.x) / 2, pos.y + (size - iconSize.y) / 2}, iconColor, parameters._icon.c_str());
        if (parameters._secondIcon.has_value()) {
            drawList->AddText(
                ImGui::GetFont(),
                ImGui::GetFontSize() * parameters._secondIconScale,
                {pos.x + scale(parameters._secondIconOffset.x), pos.y + scale(parameters._secondIconOffset.y)},
                iconColor,
                parameters._secondIcon->c_str());
        }
        ImGui::PopFont();

        if (parameters._selected) {
            drawList->AddRectFilled(
                {pos.x + scale(ToolbarSelectionBarInset), pos.y + size - scale(ToolbarSelectionBarBottom + ToolbarSelectionBarHeight)},
                {pos.x + size - scale(ToolbarSelectionBarInset), pos.y + size - scale(ToolbarSelectionBarBottom)},
                Const::ToolbarSelectionBarColor,
                scale(1.0f));
        }

        auto tooltip = parameters._tooltip.value_or(parameters._name);
        if (!tooltip.empty()) {
            AlienGui::Tooltip(AlienGui::TooltipParameters().text(tooltip));
        }
        if (clicked) {
            pendingAction = parameters._action;
        }
    }

    void processToolbarMenu(std::vector<AlienGui::ToolbarItem> const& items, int splitIndex, std::function<void()>& pendingAction)
    {
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, static_cast<ImVec4>(Const::ToolbarMenuHoveredColor));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, static_cast<ImVec4>(Const::ToolbarMenuHoveredColor));
        if (ImGui::BeginPopup("##toolbarMenu")) {
            auto drawList = ImGui::GetWindowDrawList();
            auto rowHeight = scale(ToolbarMenuRowHeight);
            auto iconFont = StyleService::get().getIconFont();
            auto iconSize = scale(ToolbarMenuIconSize);
            for (auto const& [index, item] : items | boost::adaptors::indexed(0)) {
                if (index < splitIndex) {
                    continue;
                }
                if (item._isSeparator) {
                    ImGui::Separator();
                    continue;
                }
                auto const& parameters = item._parameters;
                ImGui::PushID(toInt(index));
                auto rowPos = ImGui::GetCursorScreenPos();
                auto flags = parameters._disabled ? ImGuiSelectableFlags_Disabled : ImGuiSelectableFlags_None;
                if (ImGui::Selectable("##row", false, flags, {0, rowHeight})) {
                    pendingAction = parameters._action;
                    ImGui::CloseCurrentPopup();
                }
                if (parameters._tooltip.has_value()) {
                    AlienGui::Tooltip(AlienGui::TooltipParameters().text(*parameters._tooltip));
                }
                auto iconColor = parameters._disabled ? Const::ToolbarButtonDisabledTextColor : Const::ToolbarButtonTextColor;
                auto textColor = parameters._disabled ? Const::TextFaintColor : Const::TextBaseColor;
                drawList->AddText(
                    iconFont, iconSize, {rowPos.x + scale(ToolbarMenuIconOffset), rowPos.y + (rowHeight - iconSize) / 2}, iconColor, parameters._icon.c_str());
                auto textSize = ImGui::CalcTextSize(parameters._name.c_str());
                drawList->AddText({rowPos.x + scale(ToolbarMenuTextOffset), rowPos.y + (rowHeight - textSize.y) / 2}, textColor, parameters._name.c_str());
                ImGui::PopID();
            }
            ImGui::EndPopup();
        }
        ImGui::PopStyleColor(2);
    }
}

AlienGui::ToolbarItem AlienGui::ToolbarItem::createButton(ToolbarItemParameters const& parameters)
{
    ToolbarItem result;
    result._parameters = parameters;
    return result;
}

AlienGui::ToolbarItem AlienGui::ToolbarItem::createSeparator()
{
    ToolbarItem result;
    result._isSeparator = true;
    return result;
}

void AlienGui::Toolbar(ToolbarParameters const& parameters, std::vector<ToolbarItem> const& items)
{
    ImGui::PushID(parameters._id.c_str());

    auto buttonSize = scale(ToolbarButtonSize);
    auto groupPadding = scale(ToolbarGroupPadding);
    auto toolbarHeight = buttonSize + 2 * groupPadding;
    auto startPos = ImGui::GetCursorScreenPos();
    auto toolbarWidth = ImGui::GetContentRegionAvail().x;
    auto trailingWidth = scale(parameters._trailingWidth);
    auto splitIndex = calcToolbarSplitIndex(items, toolbarWidth - trailingWidth);
    auto hasOverflow = splitIndex < toInt(items.size());

    std::function<void()> pendingAction;
    auto drawList = ImGui::GetWindowDrawList();

    auto groupPos = startPos;
    for (auto const& group : calcToolbarGroups(items, splitIndex)) {
        auto numButtons = toFloat(group.size());
        auto groupWidth = numButtons * buttonSize + (numButtons - 1) * scale(ToolbarItemSpacing) + 2 * groupPadding;
        drawList->AddRectFilled(groupPos, {groupPos.x + groupWidth, groupPos.y + toolbarHeight}, Const::ToolbarGroupColor, scale(ToolbarGroupRounding));

        auto buttonPos = ImVec2{groupPos.x + groupPadding, groupPos.y + groupPadding};
        for (auto const& index : group) {
            ImGui::PushID(index);
            processToolbarButton(items.at(index)._parameters, buttonPos, pendingAction);
            ImGui::PopID();
            buttonPos.x += buttonSize + scale(ToolbarItemSpacing);
        }
        groupPos.x += groupWidth + scale(ToolbarGroupSpacing);
    }

    auto rightBorder = startPos.x + toolbarWidth;
    auto overflowPos = rightBorder - scale(ToolbarOverflowSize);

    if (parameters._trailing) {
        auto trailingHeight = parameters._trailingAsButton ? buttonSize : ImGui::GetTextLineHeight() + 2 * scale(ChipPaddingY);
        auto trailingPos = (hasOverflow ? overflowPos - scale(ToolbarOverflowSpacing) : rightBorder) - trailingWidth;
        ImGui::SetCursorScreenPos({trailingPos, startPos.y + (toolbarHeight - trailingHeight) / 2});

        if (parameters._trailingAsButton) {
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ImGui::GetStyle().FramePadding.x, (buttonSize - ImGui::GetTextLineHeight()) / 2));
            ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, scale(ToolbarButtonRounding));
        }
        parameters._trailing();
        if (parameters._trailingAsButton) {
            ImGui::PopStyleVar(2);
        }
    }

    if (hasOverflow) {
        auto overflowSize = scale(ToolbarOverflowSize);
        ImGui::SetCursorScreenPos({overflowPos, startPos.y + (toolbarHeight - overflowSize) / 2});
        ImGui::InvisibleButton("##overflow", {overflowSize, overflowSize});
        auto hovered = ImGui::IsItemHovered();
        if (ImGui::IsItemClicked()) {
            ImGui::OpenPopup("##toolbarMenu");
        }
        auto opened = ImGui::IsPopupOpen("##toolbarMenu");

        auto iconFont = StyleService::get().getIconFont();
        auto iconFontSize = scale(ToolbarOverflowIconSize);
        auto iconSize = iconFont->CalcTextSizeA(iconFontSize, FLT_MAX, 0.0f, ICON_FA_ELLIPSIS_H);
        drawList->AddText(
            iconFont,
            iconFontSize,
            {overflowPos + (overflowSize - iconSize.x) / 2, startPos.y + (toolbarHeight - iconSize.y) / 2},
            hovered || opened ? Const::ToolbarOverflowHoveredColor : Const::ToolbarOverflowColor,
            ICON_FA_ELLIPSIS_H);
        Tooltip(TooltipParameters().text("Show remaining actions"));

        auto menuWidth = 0.0f;
        for (auto const& [index, item] : items | boost::adaptors::indexed(0)) {
            if (index >= splitIndex && !item._isSeparator) {
                menuWidth = std::max(menuWidth, ImGui::CalcTextSize(item._parameters._name.c_str()).x);
            }
        }
        menuWidth += scale(ToolbarMenuTextOffset + ToolbarMenuRightPadding);
        ImGui::SetNextWindowPos({rightBorder - menuWidth, startPos.y + toolbarHeight + scale(ToolbarMenuSpacing)});
        ImGui::SetNextWindowSize({menuWidth, 0.0f});
        processToolbarMenu(items, splitIndex, pendingAction);
    }

    ImGui::SetCursorScreenPos(startPos);
    ImGui::Dummy({toolbarWidth, toolbarHeight});

    if (parameters._bottomSeparator) {
        Separator();
    }
    ImGui::PopID();

    if (pendingAction) {
        pendingAction();
    }
}

float AlienGui::CalcToolbarWidth(std::vector<ToolbarItem> const& items)
{
    return calcToolbarWidth(items, toInt(items.size()));
}

float AlienGui::CalcToolbarHeight()
{
    return scale(ToolbarButtonSize) + 2 * scale(ToolbarGroupPadding);
}

void AlienGui::PushFloatingCardStyle(float padding)
{
    ImGui::PushStyleColor(ImGuiCol_WindowBg, static_cast<ImVec4>(Const::FloatingCardBackgroundColor));
    ImGui::PushStyleColor(ImGuiCol_Border, static_cast<ImVec4>(Const::FloatingCardBorderColor));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(scale(padding), scale(padding)));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, scale(FloatingCardRounding));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
}

void AlienGui::PopFloatingCardStyle()
{
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(2);
}

void AlienGui::VerticalSeparator(float height)
{
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    auto cursorPos = ImGui::GetCursorScreenPos();
    auto color = ImColor(ImGui::GetStyle().Colors[ImGuiCol_Border]);
    color.Value.w *= ImGui::GetStyle().Alpha;
    auto padding = ImGui::GetStyle().FramePadding.x;
    drawList->AddLine(
        ImVec2(cursorPos.x + padding / 2, cursorPos.y - ImGui::GetStyle().FramePadding.y),
        ImVec2(cursorPos.x + padding / 2, cursorPos.y + scale(height)),
        color,
        2.0f);
    ImGui::Dummy(ImVec2(padding /** 2*/, 1));
}

void AlienGui::Chip(ChipParameters const& parameters)
{
    auto hasBackground = parameters._backgroundColor.has_value();
    auto hasDot = parameters._dotColor.has_value();
    auto hasText = !parameters._text.empty();

    auto textSize = hasText ? ImGui::CalcTextSize(parameters._text.c_str()) : ImVec2(0, 0);
    auto dotSize = hasDot ? scale(parameters._dotSize) : 0.0f;
    auto paddingX = hasBackground ? scale(ChipPaddingX) : 0.0f;
    auto paddingY = hasBackground ? scale(ChipPaddingY) : 0.0f;
    auto dotWidth = hasDot ? dotSize + (hasText ? scale(ChipDotTextSpacing) : 0.0f) : 0.0f;

    auto contentHeight = std::max(ImGui::GetTextLineHeight(), dotSize);
    auto size = ImVec2(textSize.x + paddingX * 2 + dotWidth, contentHeight + paddingY * 2);

    auto drawList = ImGui::GetWindowDrawList();
    auto pos = ImGui::GetCursorScreenPos();
    if (hasBackground) {
        drawList->AddRectFilled(pos, {pos.x + size.x, pos.y + size.y}, *parameters._backgroundColor, size.y / 2);
    }
    if (hasDot) {
        drawList->AddRectFilled(
            {pos.x + paddingX, pos.y + (size.y - dotSize) / 2},
            {pos.x + paddingX + dotSize, pos.y + (size.y + dotSize) / 2},
            *parameters._dotColor,
            dotSize / 3);
    }
    if (hasText) {
        drawList->AddText({pos.x + paddingX + dotWidth, pos.y + (size.y - textSize.y) / 2}, parameters._textColor, parameters._text.c_str());
    }

    ImGui::Dummy(size);
    if (parameters._spacing.has_value()) {
        ImGui::SameLine(0, scale(*parameters._spacing));
    }
}

bool AlienGui::Button(std::string const& text, float size)
{
    /*
    auto color = Const::ButtonColor;
    float h, s, v;
    ImGui::ColorConvertRGBtoHSV(color.Value.x, color.Value.y, color.Value.z, h, s, v);
    ImGui::PushStyleColor(ImGuiCol_Button, (ImVec4)ImColor::HSV(h, s * 0.6f, v * 0.3f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, (ImVec4)ImColor::HSV(h, s * 0.7f, v * 0.4f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, (ImVec4)ImColor::HSV(h, s * 0.8f, v * 0.6f));
    ImGui::PushStyleColor(ImGuiCol_Text, (ImU32)Const::ButtonColor);
*/
    auto result = ImGui::Button(text.c_str(), ImVec2(scale(size), 0));
    /*
    ImGui::PopStyleColor(4);
*/
    return result;
}

bool AlienGui::CollapseButton(bool collapsed)
{
    ImGui::PushStyleColor(ImGuiCol_Button, (ImVec4)ImColor::HSV(0, 0, 0, 0));
    auto result = ImGui::ArrowButton("##collapseButton", collapsed ? ImGuiDir_Right : ImGuiDir_Down);
    ImGui::PopStyleColor(1);
    return result;
}

namespace
{
    void drawTitlebarButtonBackground(ImVec2 const& iconCenter, float iconSize)
    {
        auto pressed = ImGui::IsItemActive();
        auto hovered = ImGui::IsItemHovered();
        if (!hovered && !pressed) {
            return;
        }
        auto bgColor = hovered && pressed ? ImGui::GetColorU32(ImGuiCol_ButtonActive) : ImGui::GetColorU32(ImGuiCol_ButtonHovered);
        ImGui::GetWindowDrawList()->AddCircleFilled(iconCenter, iconSize * 0.6f, bgColor, 12);
    }
}

bool AlienGui::MaximizeButton(RealVector2D const& pos, float iconSize, bool maximized)
{
    auto iconCenter = ImVec2(pos.x + iconSize * 0.5f, pos.y + iconSize * 0.5f);

    ImGui::SetCursorScreenPos({pos.x, pos.y});
    auto clicked = ImGui::InvisibleButton("MaximizeButton", ImVec2(iconSize, iconSize));

    drawTitlebarButtonBackground(iconCenter, iconSize);

    auto icon = maximized ? ICON_FA_COMPRESS_ARROWS_ALT : ICON_FA_EXPAND_ARROWS_ALT;
    ImGui::GetWindowDrawList()->AddText(
        StyleService::get().getIconFont(),
        iconSize * 0.7f,
        ImVec2(iconCenter.x - iconSize * 0.31f, iconCenter.y - iconSize * 0.22f),
        ImGui::GetColorU32(ImGuiCol_Text),
        icon);

    return clicked;
}

bool AlienGui::CloseButton(RealVector2D const& pos, float iconSize)
{
    auto iconCenter = ImVec2(pos.x + iconSize * 0.5f, pos.y + iconSize * 0.5f);

    ImGui::SetCursorScreenPos({pos.x, pos.y});
    auto clicked = ImGui::InvisibleButton("CloseButton", ImVec2(iconSize, iconSize));

    drawTitlebarButtonBackground(iconCenter, iconSize);

    auto iconColor = ImGui::GetColorU32(ImGuiCol_Text);
    auto radius = iconSize * 0.3f;
    auto thickness = scale(1.0f);
    auto drawList = ImGui::GetWindowDrawList();
    drawList->AddLine(ImVec2(iconCenter.x - radius, iconCenter.y - radius), ImVec2(iconCenter.x + radius, iconCenter.y + radius), iconColor, thickness);
    drawList->AddLine(ImVec2(iconCenter.x + radius, iconCenter.y - radius), ImVec2(iconCenter.x - radius, iconCenter.y + radius), iconColor, thickness);

    return clicked;
}

bool AlienGui::BeginTreeNode(TreeNodeParameters const& parameters, bool* expandButtonClicked)
{
    auto id = ImGui::GetID(parameters._name.c_str());
    ImGui::PushID(id);
    id = ImGui::GetID("");

    auto isFirstEncounter = _treeNodeInfoById.find(id) == _treeNodeInfoById.end();
    auto& treeNodeInfo = _treeNodeInfoById[id];
    if (parameters._startBlinking) {
        treeNodeInfo.startBlinkingTimepoint = std::chrono::steady_clock::now();
    }

    if (isFirstEncounter) {
        auto it = _savedTreeNodeStatesByName.find(parameters._name);
        bool open = (it != _savedTreeNodeStatesByName.end()) ? it->second : parameters._defaultOpen;
        ImGui::SetNextItemOpen(open);
    }

    // The content of a collapsed tree node is not processed, therefore the tree node opens itself after a click on the expand button
    if (treeNodeInfo.openRequested) {
        ImGui::SetNextItemOpen(true);
        treeNodeInfo.openRequested = false;
    }

    int highlightCountdown = 0;
    if (treeNodeInfo.startBlinkingTimepoint.has_value()) {
        highlightCountdown = std::max(
            0,
            toInt(
                1000
                - std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - treeNodeInfo.startBlinkingTimepoint.value())
                      .count()));
        if (highlightCountdown > 0) {
            ImGui::SetScrollHereY();
        }
    }

    ImColor header, headerHovered, headerActive;
    if (parameters._rank == TreeNodeRank::High) {
        header = Const::TreeNodeHighColor;
        headerHovered = Const::TreeNodeHighHoveredColor;
        headerActive = Const::TreeNodeHighActiveColor;
    } else if (parameters._rank == TreeNodeRank::Default) {
        header = Const::TreeNodeDefaultColor;
        headerHovered = Const::TreeNodeDefaultHoveredColor;
        headerActive = Const::TreeNodeDefaultActiveColor;
    } else if (parameters._rank == TreeNodeRank::Low) {
        header = Const::TreeNodeLowColor;
        headerHovered = Const::TreeNodeLowHoveredColor;
        headerActive = Const::TreeNodeLowActiveColor;
    }
    float h, s, v;
    ImGui::ColorConvertRGBtoHSV(header.Value.x, header.Value.y, header.Value.z, h, s, v);
    v = std::min(1.0f, v * (1.0f + toFloat(highlightCountdown) / 1000));
    h = h + toFloat(highlightCountdown) / 5000;
    header = ImColor::HSV(h, s, v);

    ImGui::PushStyleColor(ImGuiCol_Header, header.Value);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, headerHovered.Value);
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, headerActive.Value);
    ImGuiTreeNodeFlags treeNodeClosedFlags = ImGuiTreeNodeFlags_FramePadding | ImGuiTreeNodeFlags_Framed;
    ImGuiTreeNodeFlags treeNodeOpenFlags = treeNodeClosedFlags | ImGuiTreeNodeFlags_DefaultOpen;

    //if (forceTreeNodeOpen) {
    //    ImGui::SetNextItemOpen(true);
    //    treeNodeClosedFlags |= ImGuiTreeNodeFlags_Bullet;
    //    treeNodeOpenFlags |= ImGuiTreeNodeFlags_Bullet;
    //}
    ImGui::PushFont(StyleService::get().getSmallBoldFont());

    auto refPos = ImGui::GetCursorScreenPos();
    refPos.x += scale(28.0f);

    if (expandButtonClicked) {
        ImGui::SetNextItemAllowOverlap();
    }
    bool result = ImGui::TreeNodeEx(parameters._name.c_str(), parameters._defaultOpen ? treeNodeOpenFlags : treeNodeClosedFlags);

    if (parameters._highlightedSubString.has_value()) {
        hightlightSubstring(parameters._name, parameters._highlightedSubString.value(), refPos);
    }

    ImGui::PopFont();
    ImGui::PopStyleColor(3);

    if (expandButtonClicked) {
        *expandButtonClicked = drawExpandButton(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), scale(7.0f));
        if (*expandButtonClicked) {
            treeNodeInfo.openRequested = true;
        }
    }

    treeNodeInfo.isOpen = result;
    _savedTreeNodeStatesByName[parameters._name] = result;

    // Store the ID on the stack so EndTreeNode can retrieve it
    _treeNodeIdStack.push_back(id);

    return result;
}

void AlienGui::EndTreeNode()
{
    // Retrieve the ID from the stack
    CHECK(!_treeNodeIdStack.empty());

    auto id = _treeNodeIdStack.back();
    _treeNodeIdStack.pop_back();

    if (_treeNodeInfoById.at(id).isOpen) {
        ImGui::TreePop();
    }
    ImGui::PopID();
}

namespace
{
    void pushGroupStyleTabColors()
    {
        for (auto color : GroupStyleTransparentTabColors) {
            ImGui::PushStyleColor(color, ImVec4(0, 0, 0, 0));
        }
    }

    void popGroupStyleTabColors()
    {
        ImGui::PopStyleColor(toInt(GroupStyleTransparentTabColors.size()));
    }
}

bool AlienGui::BeginTabBar(TabBarParameters const& parameters)
{
    auto isGroupStyle = parameters._style == TabBarStyle::Group;
    if (isGroupStyle) {
        // Same vertical placement as the header of a group
        ImGui::Spacing();
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y);
        pushGroupStyleTabColors();
    }

    ImGuiTabBarFlags flags = ImGuiTabBarFlags_FittingPolicyResizeDown;
    if (parameters._reorderable) {
        flags |= ImGuiTabBarFlags_Reorderable;
    }
    if (parameters._autoSelectNewTabs) {
        flags |= ImGuiTabBarFlags_AutoSelectNewTabs;
    }
    auto result = ImGui::BeginTabBar(parameters._id.c_str(), flags);

    if (isGroupStyle) {
        popGroupStyleTabColors();
    }
    if (result) {
        _tabBarStyleStack.emplace_back(parameters._style);
    }
    return result;
}

void AlienGui::EndTabBar()
{
    if (_tabBarStyleStack.back() == TabBarStyle::Group) {
        auto tabBar = ImGui::GetCurrentTabBar();
        auto fillStartX = tabBar->BarRect.Min.x + tabBar->WidthAllTabs + ImGui::GetStyle().ItemInnerSpacing.x;
        if (fillStartX < tabBar->BarRect.Max.x) {
            drawGroupHeaderBackground(
                ImGui::GetWindowDrawList(), ImVec2(fillStartX, tabBar->BarRect.Min.y), tabBar->BarRect.Max, Const::GroupDefaultColor, false);
        }
    }
    _tabBarStyleStack.pop_back();
    ImGui::EndTabBar();
}

void AlienGui::SmallIcon(SmallIconParameters const& parameters)
{
    auto iconSize = ImGui::GetFontSize() * SmallIconScale;
    auto iconPos = ImVec2(parameters._pos.x, parameters._pos.y + (ImGui::GetTextLineHeight() - iconSize) / 2);
    ImGui::GetWindowDrawList()->AddText(ImGui::GetFont(), iconSize, iconPos, parameters._color, parameters._icon.c_str());
}

namespace
{
    struct TabItemPadding
    {
        float left = 0;
        float right = 0;
    };

    TabItemPadding calcTabItemPadding(AlienGui::TabBarStyle style, bool hasCloseButton)
    {
        if (style == AlienGui::TabBarStyle::Group) {
            return {.left = scale(GroupAccentBarWidth) + scale(AlienGui::GroupTextIndent), .right = scale(AlienGui::GroupTextIndent)};
        }
        auto const& imguiStyle = ImGui::GetStyle();
        auto closeButtonWidth = hasCloseButton ? imguiStyle.ItemInnerSpacing.x + ImGui::GetFontSize() : 1.0f;
        return {.left = imguiStyle.FramePadding.x, .right = imguiStyle.FramePadding.x + closeButtonWidth};
    }

    float calcTabMarkerWidth(AlienGui::TabItemParameters const& parameters)
    {
        return parameters._markerColor.has_value() ? scale(TabMarkerSize) + ImGui::GetStyle().ItemInnerSpacing.x : 0.0f;
    }

    float calcTabBadgeSpacing(AlienGui::TabItemParameters const& parameters)
    {
        return parameters._badgeSpacing.has_value() ? scale(*parameters._badgeSpacing) : ImGui::GetStyle().ItemInnerSpacing.x;
    }

    float calcTabBadgeIconWidth(AlienGui::TabBadgeParameters const& badge)
    {
        if (badge._markerRadius.has_value()) {
            return scale(*badge._markerRadius) * 2 + ImGui::GetStyle().ItemInnerSpacing.x;
        }
        if (badge._icon.empty()) {
            return 0.0f;
        }
        auto iconWidth = badge._smallIcon ? calcSmallIconWidth(badge._icon) : ImGui::CalcTextSize(badge._icon.c_str()).x;
        return iconWidth + ImGui::GetStyle().ItemInnerSpacing.x;
    }

    float calcTabBadgesWidth(AlienGui::TabItemParameters const& parameters)
    {
        auto result = 0.0f;
        for (auto const& badge : parameters._badges) {
            result += calcTabBadgeSpacing(parameters) + calcTabBadgeIconWidth(badge) + ImGui::CalcTextSize(badge._text.c_str()).x;
        }
        return result;
    }

    void drawTabBadges(ImDrawList* drawList, AlienGui::TabItemParameters const& parameters, float posX, float textPosY)
    {
        for (auto const& badge : parameters._badges) {
            posX += calcTabBadgeSpacing(parameters);
            auto iconColor = badge._iconColor.value_or(badge._color);
            if (badge._markerRadius.has_value()) {
                auto radius = scale(*badge._markerRadius);
                drawList->AddCircleFilled({posX + radius, textPosY + ImGui::GetTextLineHeight() / 2}, radius, iconColor);
            } else if (!badge._icon.empty()) {
                if (badge._smallIcon) {
                    AlienGui::SmallIcon(AlienGui::SmallIconParameters().icon(badge._icon).pos({posX, textPosY}).color(iconColor));
                } else {
                    drawList->AddText(ImVec2(posX, textPosY), iconColor, badge._icon.c_str());
                }
            }
            posX += calcTabBadgeIconWidth(badge);
            drawList->AddText(ImVec2(posX, textPosY), badge._color, badge._text.c_str());
            posX += ImGui::CalcTextSize(badge._text.c_str()).x;
        }
    }

    void drawTabItem(AlienGui::TabItemParameters const& parameters, AlienGui::TabBarStyle style, TabItemPadding const& padding, bool selected)
    {
        auto drawList = ImGui::GetWindowDrawList();
        auto tabMin = ImGui::GetItemRectMin();
        auto tabMax = ImGui::GetItemRectMax();
        auto isGroupStyle = style == AlienGui::TabBarStyle::Group;

        if (isGroupStyle) {
            auto color = selected ? Const::GroupHighColor : (ImGui::IsItemHovered() ? Const::HeaderHoveredColor : Const::GroupDefaultColor);
            drawGroupHeaderBackground(drawList, tabMin, tabMax, color, selected);
        }

        // Tabs shrink when they no longer fit, so keep the content inside its own tab
        auto contentMaxX = std::max(tabMin.x, tabMax.x - padding.right);
        drawList->PushClipRect(tabMin, ImVec2(contentMaxX, tabMax.y), true);

        auto posX = tabMin.x + padding.left;
        auto textPosY = tabMin.y + ImGui::GetStyle().FramePadding.y;
        if (parameters._markerColor.has_value()) {
            auto markerSize = scale(TabMarkerSize);
            auto markerTop = tabMin.y + (tabMax.y - tabMin.y - markerSize) / 2;
            drawList->AddRectFilled({posX, markerTop}, {posX + markerSize, markerTop + markerSize}, *parameters._markerColor, scale(TabMarkerRounding));
            posX += calcTabMarkerWidth(parameters);
        }

        auto nameSize = ImGui::CalcTextSize(parameters._name.c_str());
        auto nameMaxX = parameters._clipBadges ? contentMaxX : std::max(posX, contentMaxX - calcTabBadgesWidth(parameters));
        if (isGroupStyle) {
            ImGui::PushStyleColor(ImGuiCol_Text, selected ? Const::GroupHighTextColor.Value : Const::GroupTextColor.Value);
        }
        ImGui::RenderTextEllipsis(
            drawList, ImVec2(posX, textPosY), ImVec2(nameMaxX, tabMax.y), nameMaxX, nameMaxX, parameters._name.c_str(), nullptr, &nameSize);
        if (isGroupStyle) {
            ImGui::PopStyleColor();
        }

        drawTabBadges(drawList, parameters, std::min(posX + nameSize.x, nameMaxX), textPosY);
        drawList->PopClipRect();

        if (parameters._tooltip.has_value()) {
            AlienGui::Tooltip(AlienGui::TooltipParameters().text(*parameters._tooltip));
        } else if (posX + nameSize.x > nameMaxX) {
            AlienGui::Tooltip(AlienGui::TooltipParameters().text(parameters._name));
        }
    }
}

bool AlienGui::BeginTabItem(TabItemParameters const& parameters)
{
    auto style = _tabBarStyleStack.back();
    auto isGroupStyle = style == TabBarStyle::Group;
    auto padding = calcTabItemPadding(style, parameters._open != nullptr);
    auto width =
        padding.left + calcTabMarkerWidth(parameters) + ImGui::CalcTextSize(parameters._name.c_str()).x + calcTabBadgesWidth(parameters) + padding.right;
    ImGui::SetNextItemWidth(std::min(width, ImGui::GetFontSize() * MaxTabWidthInFontSizes));

    if (isGroupStyle) {
        pushGroupStyleTabColors();
    }
    auto label = "###" + (parameters._id.empty() ? parameters._name : parameters._id);
    auto result = ImGui::BeginTabItem(label.c_str(), parameters._open, parameters._selected ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None);
    if (isGroupStyle) {
        popGroupStyleTabColors();
    }

    if (ImGui::IsItemVisible()) {
        drawTabItem(parameters, style, padding, result);
    }
    if (result && isGroupStyle) {
        // Same spacing below the tabs as below the header of a group
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() - ImGui::GetStyle().FramePadding.y);
        ImGui::Spacing();
        ImGui::Spacing();
    }
    return result;
}

void AlienGui::EndTabItem()
{
    ImGui::EndTabItem();
}

bool AlienGui::TrailingTabButton(TrailingTabButtonParameters const& parameters)
{
    auto result = ImGui::TabItemButton(parameters._text.c_str(), ImGuiTabItemFlags_Trailing | ImGuiTabItemFlags_NoTooltip);
    if (parameters._tooltip.has_value()) {
        Tooltip(TooltipParameters().text(*parameters._tooltip));
    }
    return result;
}

void AlienGui::TabBar(TabBarParameters const& parameters, std::vector<TabItemParameters> const& items, int& selectedIndex)
{
    auto tabBarId = ImGui::GetID(parameters._id.c_str());
    if (!BeginTabBar(parameters)) {
        return;
    }

    // ImGui applies a selection one frame later, so a requested index is reported unchanged until then
    auto [lastSelectedIndexIter, isNewTabBar] = _selectedTabIndexByTabBarId.try_emplace(tabBarId, selectedIndex);
    auto& lastSelectedIndex = lastSelectedIndexIter->second;
    auto selectionRequested = isNewTabBar || selectedIndex != lastSelectedIndex;
    auto newSelectedIndex = selectedIndex;
    for (auto const& [index, item] : items | boost::adaptors::indexed(0)) {
        auto itemParameters = item;
        itemParameters._selected = selectionRequested && toInt(index) == selectedIndex;
        if (BeginTabItem(itemParameters)) {
            if (!selectionRequested) {
                newSelectedIndex = toInt(index);
            }
            EndTabItem();
        }
    }
    EndTabBar();

    selectedIndex = newSelectedIndex;
    lastSelectedIndex = newSelectedIndex;
}

bool AlienGui::Button(ButtonParameters const& parameters)
{
    auto width = ImGui::GetContentRegionAvail().x - StyleService::get().scale(parameters._textWidth);
    auto result = ImGui::Button(parameters._buttonText.c_str(), {width, 0});
    ImGui::SameLine();

    if (parameters._showDisabledRevertButton) {
        ImGui::BeginDisabled(true);
        RevertButton(parameters._name);
        ImGui::EndDisabled();
        ImGui::SameLine();
    }
    AlienGui::Text(AlienGui::TextParameters().text(parameters._name.c_str()));
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }
    return result;
}

bool AlienGui::ActionButton(ActionButtonParameters const& parameters)
{
    auto textColor = parameters._textColor.value_or(parameters._highlighted ? Const::ActionButtonHighlightedTextColor : Const::ActionButtonTextColor);
    ImGui::PushStyleColor(ImGuiCol_Text, textColor.Value);
    ImGui::PushStyleColor(ImGuiCol_Button, !parameters._transparentBackground ? Const::ActionButtonBackgroundColor.Value : ImColor::HSV(0, 0, 0, 0).Value);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, Const::ActionButtonHoveredColor.Value);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, Const::ActionButtonActiveColor.Value);
    auto padding = ImGui::GetStyle().FramePadding;
    auto size = ImVec2{CalcActionButtonWidth(parameters), ImGui::CalcTextSize(parameters._buttonText.c_str()).y + padding.y * 2};
    auto cursorPos = ImGui::GetCursorScreenPos();

    // The text leaves the room in front of it to the small icon
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2{parameters._smallIcon.has_value() ? 1.0f : 0.5f, 0.5f});
    auto result = ImGui::Button(parameters._buttonText.c_str(), size);
    ImGui::PopStyleVar();
    if (parameters._smallIcon.has_value()) {
        SmallIcon(SmallIconParameters()
                      .icon(*parameters._smallIcon)
                      .pos({cursorPos.x + padding.x, cursorPos.y + padding.y})
                      .color(ImColor(ImGui::GetColorU32(ImGuiCol_Text))));
    }
    if (parameters._frame) {
        ImGui::GetWindowDrawList()->AddRect(
            cursorPos, {cursorPos.x + size.x, cursorPos.y + size.y}, ImColor::HSV(0.54f, 0.43f, 0.5f), ImGui::GetStyle().FrameRounding);
    }
    ImGui::PopStyleColor(4);

    if (parameters._tooltip) {
        AlienGui::Tooltip(AlienGui::TooltipParameters().text(*parameters._tooltip));
    }

    return result;
}

float AlienGui::CalcActionButtonWidth(ActionButtonParameters const& parameters)
{
    auto width = ImGui::CalcTextSize(parameters._buttonText.c_str()).x + ImGui::GetStyle().FramePadding.x * 2;
    if (parameters._smallIcon.has_value()) {
        width += calcSmallIconWidth(*parameters._smallIcon) + ImGui::CalcTextSize("  ").x;
    }
    return width;
}

void AlienGui::Spinner(SpinnerParameters const& parameters)
{
    static std::optional<std::chrono::steady_clock::time_point> spinnerRefTimepoint;
    static float spinnerAngle = 0;
    if (!spinnerRefTimepoint.has_value()) {
        spinnerRefTimepoint = std::chrono::steady_clock::now();
    }
    auto now = std::chrono::steady_clock::now();
    auto duration = toFloat(std::chrono::duration_cast<std::chrono::milliseconds>(now - *spinnerRefTimepoint).count());

    ImDrawList* drawList = ImGui::GetWindowDrawList();

    AlienGui::RotateStart(drawList);
    auto font = StyleService::get().getIconFont();
    auto text = ICON_FA_SPINNER;
    ImVec4 clipRect(-100000.0f, -100000.0f, 100000.0f, 100000.0f);
    font->RenderText(
        drawList,
        scale(30.0f),
        {parameters._pos.x - scale(15.0f), parameters._pos.y - scale(80.0f)},
        ImColor::HSV(0.5f, 0.1f, 1.0f, std::min(1.0f, duration / 500)),
        clipRect,
        text,
        text + strlen(text),
        0.0f,
        false);

    auto angle = sinf(duration * Const::DegToRad / 10 - Const::Pi / 2) * 4 + 6.0f;
    spinnerAngle += angle;
    AlienGui::RotateEnd(spinnerAngle, drawList);
}

void AlienGui::StatusBar(StatusBarParameters const& parameters)
{
    AlienGui::Separator();

    if (parameters._warningItem.has_value()) {
        auto spaceWidth = ImGui::CalcTextSize(" ").x;
        auto iconWidth = calcSmallIconWidth(ICON_FA_EXCLAMATION_TRIANGLE);
        auto text = *parameters._warningItem + " ";
        auto pos = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(spaceWidth * 2 + iconWidth + ImGui::CalcTextSize(text.c_str()).x, ImGui::GetTextLineHeight()));
        auto drawList = ImGui::GetWindowDrawList();
        AlienGui::SmallIcon(AlienGui::SmallIconParameters().icon(ICON_FA_EXCLAMATION_TRIANGLE).pos({pos.x + spaceWidth, pos.y}).color(Const::WarningColor));
        drawList->AddText(ImVec2(pos.x + spaceWidth * 2 + iconWidth, pos.y), Const::WarningColor, text.c_str());
        if (parameters._warningClickedFunc.has_value()) {
            if (ImGui::IsItemHovered()) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            }
            if (ImGui::IsItemClicked()) {
                (*parameters._warningClickedFunc)();
            }
        }
        if (parameters._warningTooltip.has_value()) {
            Tooltip(TooltipParameters().text(*parameters._warningTooltip).delay(false));
        }
        ImGui::SameLine(0, 0);
    }

    std::string text;
    for (auto const& infoItem : parameters._infoItems) {
        text += " " ICON_FA_INFO_CIRCLE " " + infoItem + " ";
    }
    ImGui::PushStyleColor(ImGuiCol_Text, (ImVec4)Const::StatusBarTextColor);
    AlienGui::Text(AlienGui::TextParameters().text(text));
    ImGui::PopStyleColor();
}

void AlienGui::Tooltip(TooltipParameters const& parameters)
{
    if (ImGui::IsItemHovered(parameters._hoveredFlags) && (!parameters._delay || GImGui->HoveredIdTimer > HoveredTimer)) {
        ImGui::BeginTooltip();
        ImGui::PushStyleColor(ImGuiCol_Text, Const::TextTooltipColor.Value);
        if (parameters._contentFunc.has_value()) {
            (*parameters._contentFunc)();
        } else {
            auto text = parameters._textFunc.has_value() ? (*parameters._textFunc)() : parameters._text;
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 35.0f);
            ImGui::TextUnformatted(text.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::PopStyleColor();
        ImGui::EndTooltip();
    }
}

void AlienGui::ConvertRGBtoHSV(uint32_t rgb, float& h, float& s, float& v)
{
    return ImGui::ColorConvertRGBtoHSV(toFloat((rgb >> 16) & 0xff) / 255, toFloat((rgb >> 8) & 0xff) / 255, toFloat((rgb & 0xff)) / 255, h, s, v);
}

void AlienGui::BeginIndent()
{
    ImGui::Dummy(ImVec2(scale(22), 0));
    ImGui::SameLine();
    ImGui::BeginGroup();
}

void AlienGui::EndIndent()
{
    ImGui::EndGroup();
}

bool AlienGui::ToggleButton(ToggleButtonParameters const& parameters, bool& value)
{
    auto origValue = value;
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    float height = ImGui::GetFrameHeight();
    float width = height * 1.55f;
    float radius = height * 0.50f * 0.8f;
    height = height * 0.8f;

    ImGui::InvisibleButton(parameters._name.c_str(), ImVec2(width, height));
    if (ImGui::IsItemClicked()) {
        value = !value;
    }

    ImColor trackColor;
    if (ImGui::IsItemHovered()) {
        trackColor = value ? Const::ToggleOnHoveredColor : Const::ToggleOffHoveredColor;
    } else {
        trackColor = value ? Const::ToggleOnColor : Const::ToggleOffColor;
    }
    drawList->AddRectFilled(p, ImVec2(p.x + width, p.y + height), trackColor, height * 0.5f);

    auto knobCenter = ImVec2(p.x + radius + (value ? 1 : 0) * (width - radius * 2.0f), p.y + radius);
    drawList->AddCircleFilled(knobCenter, radius - 1.5f, Const::ToggleKnobBorderColor);
    drawList->AddCircleFilled(knobCenter, radius - 2.5f, Const::ToggleKnobColor);

    ImGui::SameLine();
    AlienGui::Text(AlienGui::TextParameters().text(parameters._name.c_str()));
    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    return value != origValue;
}

void AlienGui::SignalMemoryEditor(SignalMemoryEditorParameters const& parameters, std::vector<SignalEntryGenomeDesc>& entries)
{
    int numEntries = toInt(entries.size());
    if (AlienGui::InputInt(AlienGui::InputIntParameters().name("Number of signals").textWidth(parameters._textWidth), numEntries)) {
        numEntries = std::clamp(numEntries, 1, MAX_CELL_MEMORY_ENTRIES);
        entries.resize(numEntries, SignalEntryGenomeDesc());
    }
    if (numEntries > 0) {
        std::vector<std::string> entryTexts;
        for (auto entry : std::views::iota(0, numEntries)) {
            entryTexts.emplace_back(std::to_string(entry));
        }
        auto id = ImGui::GetID("");
        auto selectedEntry = _signalMemorySelection.contains(id) ? _signalMemorySelection.at(id) : 0;
        selectedEntry = std::min(selectedEntry, numEntries);

        AlienGui::Switcher(AlienGui::SwitcherParameters().name("Edit signal").values(entryTexts).textWidth(parameters._textWidth), &selectedEntry);

        _signalMemorySelection.insert_or_assign(id, selectedEntry);

        ImGuiStyle& style = ImGui::GetStyle();
        auto originalGrabMinSize = style.GrabMinSize;
        style.GrabMinSize = scale(8.0f);

        AlienGui::BeginIndent();
        for (int i = 0; i < STANDARD_NEURONS_PER_CELL; ++i) {
            AlienGui::SliderFloat(
                AlienGui::SliderFloatParameters().name("#" + std::to_string(i + 1)).format("%.2f").textWidth(parameters._textWidth).min(-2.0f).max(2.0f),
                &entries.at(selectedEntry)._channels.at(i));
        }
        AlienGui::EndIndent();

        style.GrabMinSize = originalGrabMinSize;
    }
}

void AlienGui::DisabledField()
{
    auto startPos = ImGui::GetCursorScreenPos();
    auto size = ImGui::GetContentRegionAvail();
    ImGui::GetWindowDrawList()->AddRectFilledMultiColor(
        {startPos.x, startPos.y},
        {startPos.x + size.x, startPos.y + size.y},
        Const::DisabledOverlayColor1,
        Const::DisabledOverlayColor2,
        Const::DisabledOverlayColor1,
        Const::DisabledOverlayColor2);
}

namespace
{
    void pushTransparentHighlightColors()
    {
        ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0, 0, 0, 0));
    }

    void popTransparentHighlightColors()
    {
        ImGui::PopStyleColor(3);
    }

    // ImGui would highlight a selected and hovered row with the plain hover color, so the row background is drawn separately
    void processTableRowBackground(bool selected)
    {
        auto hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenOverlappedByItem);
        if (selected) {
            ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0, hovered ? Const::HeaderSelectedHoveredColor : Const::HeaderColor);
        } else if (hovered) {
            ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0, Const::HeaderHoveredColor);
        }
    }

    bool processTableRowSelectable(std::string const& id, bool* selected, ImGuiSelectableFlags flags, RealVector2D const& size)
    {
        pushTransparentHighlightColors();
        auto result =
            ImGui::Selectable(id.c_str(), selected, flags | ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowItemOverlap, {size.x, size.y});
        popTransparentHighlightColors();

        processTableRowBackground(*selected);
        return result;
    }
}

bool AlienGui::TableRowSelectable(std::string const& id, bool selected, ImGuiSelectableFlags flags, RealVector2D const& size)
{
    return processTableRowSelectable(id, &selected, flags, size);
}

bool AlienGui::TableRowSelectable(std::string const& id, bool* selected, ImGuiSelectableFlags flags, RealVector2D const& size)
{
    return processTableRowSelectable(id, selected, flags, size);
}

bool AlienGui::TableRowTreeNode(std::string const& id, std::string const& text, ImGuiTreeNodeFlags flags)
{
    pushTransparentHighlightColors();
    auto result = ImGui::TreeNodeEx(id.c_str(), flags | ImGuiTreeNodeFlags_SpanAllColumns, "%s", text.c_str());
    popTransparentHighlightColors();

    processTableRowBackground((flags & ImGuiTreeNodeFlags_Selected) != 0);
    return result;
}

namespace
{
    template <typename T>
    std::string applyFormatToValue(T const& value, std::string const& format, bool allowInfinity = false, bool tryMaintainFormat = false)
    {
        if (allowInfinity && value == Infinity<T>::value) {
            return "Infinity";
        }
        if constexpr (std::is_same_v<T, float>) {
            // For small values or when maintaining format, use original format to preserve precision
            // This prevents ImGui from resetting small values (< 0.001) to zero
            if (tryMaintainFormat) {
                // Only use formatted separators for large values
                if (std::abs(value) >= 1000.0f) {
                    // Extract decimal places from format string like "%.3f"
                    int decimalPlaces = 3;  // Default
                    auto dotPos = format.find('.');
                    if (dotPos != std::string::npos) {
                        auto fPos = format.find('f', dotPos);
                        if (fPos != std::string::npos) {
                            auto decimalStr = format.substr(dotPos + 1, fPos - dotPos - 1);
                            decimalPlaces = std::stoi(decimalStr);
                        }
                    }
                    return StringHelper::format(value, decimalPlaces);
                }
                // For small values, keep original format string
                return format;
            }
            // When not maintaining format (e.g., for display in ranges), use formatted output
            int decimalPlaces = 3;  // Default
            auto dotPos = format.find('.');
            if (dotPos != std::string::npos) {
                auto fPos = format.find('f', dotPos);
                if (fPos != std::string::npos) {
                    auto decimalStr = format.substr(dotPos + 1, fPos - dotPos - 1);
                    decimalPlaces = std::stoi(decimalStr);
                }
            }
            return StringHelper::format(value, decimalPlaces);
        } else if constexpr (std::is_same_v<T, int>) {
            return StringHelper::format(value);
        } else {
            char result[16];
            snprintf(result, sizeof(result), format.c_str(), value);
            return std::string(result);
        }
    }
}

template <typename Parameter, typename T>
bool AlienGui::BasicSlider(Parameter const& parameters, T* value, bool* enabled, bool* pinned)
{
    auto constexpr PinnedButtonWidth = 22.0f;

    ImGui::PushID(parameters._name.c_str());
    ImGui::PushID(parameters._id.c_str());

    if (parameters._readOnly) {
        ImGui::BeginDisabled();
    }

    // Evaluate tiny mode
    float originalGrabMinSize = 0;
    if (parameters._tiny) {
        ImGui::SetWindowFontScale(0.8f);
        ImGuiStyle& style = ImGui::GetStyle();
        originalGrabMinSize = style.GrabMinSize;
        style.GrabMinSize = scale(4.0f);
    }

    // Enable button
    if (enabled) {
        ImGui::Checkbox("##checkbox", enabled);
        if (!(*enabled)) {
            auto numRows = parameters._colorDependence ? MAX_COLORS : 1;
            for (int row = 0; row < numRows; ++row) {
                value[row] = parameters._disabledValue[row];
            }
        }
        ImGui::SameLine();
    }

    // Color dependent button
    auto toggleButtonId = ImGui::GetID("expanded");
    auto isExpanded = _expandedColorControlIds.contains(toggleButtonId);
    if (parameters._colorDependence) {
        auto buttonResult = Button(isExpanded ? ICON_FA_MINUS_SQUARE "##toggle" : ICON_FA_PLUS_SQUARE "##toggle");
        if (buttonResult) {
            if (isExpanded) {
                _expandedColorControlIds.erase(toggleButtonId);
            } else {
                _expandedColorControlIds.insert(toggleButtonId);
            }
        }
        ImGui::SameLine();
    }

    if (enabled) {
        ImGui::BeginDisabled(!(*enabled));
    }

    bool result = false;
    float sliderPosX;
    for (int color = 0; color < MAX_COLORS; ++color) {
        if (color > 0) {
            if (!parameters._colorDependence) {
                break;
            }
            if (parameters._colorDependence && isExpanded == false) {
                break;
            }
        }
        if (color == 0) {
            sliderPosX = ImGui::GetCursorPosX();
        } else {
            ImGui::SetCursorPosX(sliderPosX);
        }

        // Color field
        ImGui::PushID(color);
        auto pinnedButtonWidth = pinned ? scale(PinnedButtonWidth) + ImGui::GetStyle().FramePadding.x : 0.0f;

        auto width = parameters._width != 0.0f ? scale(parameters._width) : ImGui::GetContentRegionAvail().x;
        if (parameters._colorDependence && isExpanded) {
            AlienGui::ColorField(parameters._customizationColors[color].toRgbColor(), 0);
            ImGui::SameLine();
        }
        auto sliderOffset = ImGui::GetCursorPosX() - sliderPosX;
        ImGui::SetNextItemWidth(width - sliderOffset - scale(parameters._textWidth) - pinnedButtonWidth);

        // Slider
        T sliderValue;
        T minValue = value[0], maxValue = value[0];
        int sliderValueColor = 0;
        std::string format;
        if (parameters._colorDependence && !isExpanded) {
            for (int color = 1; color < MAX_COLORS; ++color) {
                maxValue = std::max(maxValue, value[color]);
                if (minValue > value[color]) {
                    minValue = value[color];
                    sliderValueColor = color;
                }
            }
            if (minValue != maxValue) {
                if constexpr (std::is_same<T, float>()) {
                    format = parameters._format + " ... " + applyFormatToValue(maxValue, parameters._format, parameters._infinity);
                } else {
                    format = applyFormatToValue(minValue, parameters._format, parameters._infinity) + " ... "
                        + applyFormatToValue(maxValue, parameters._format, parameters._infinity);
                }
            } else {
                format = applyFormatToValue(value[color], parameters._format, parameters._infinity, true);
            }
            sliderValue = minValue;
        } else {
            format = applyFormatToValue(value[color], parameters._format, parameters._infinity, true);
            sliderValue = value[color];
            sliderValueColor = color;
        }
        if (parameters._infinity && value[color] == Infinity<T>::value) {
            value[color] = parameters._max;
        }

        if constexpr (std::is_same<T, float>()) {
            result |= ImGui::SliderFloat(
                "##slider", &sliderValue, parameters._min, parameters._max, format.c_str(), parameters._logarithmic ? ImGuiSliderFlags_Logarithmic : 0);
        }
        if constexpr (std::is_same<T, int>()) {
            result |= ImGui::SliderInt(
                "##slider", &sliderValue, parameters._min, parameters._max, format.c_str(), parameters._logarithmic ? ImGuiSliderFlags_Logarithmic : 0);
        }
        value[sliderValueColor] = sliderValue;

        if (parameters._infinity && value[color] == parameters._max) {
            value[color] = Infinity<T>::value;
        }
        if (parameters._colorDependence && !isExpanded && result) {
            for (int color = 1; color < MAX_COLORS; ++color) {
                value[color] = value[0];
            }
        }

        ImGui::PopID();

        if (color == 0) {

            // Pin button
            if (pinned) {
                ImGui::SameLine();
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() - ImGui::GetStyle().FramePadding.x);
                AlienGui::SelectableButton(AlienGui::SelectableButtonParameters().name(ICON_FA_THUMBTACK).width(PinnedButtonWidth), *pinned);
            }

            // Revert button
            if (parameters._defaultValue) {
                ImGui::SameLine();

                auto equal = true;
                auto numRows = parameters._colorDependence ? MAX_COLORS : 1;
                for (int row = 0; row < numRows; ++row) {
                    if (value[row] != parameters._defaultValue[row]) {
                        equal = false;
                        break;
                    }
                }
                if (parameters._defaultEnabledValue) {
                    if (*parameters._defaultEnabledValue != *enabled) {
                        equal = false;
                    }
                }
                ImGui::BeginDisabled(equal);
                if (RevertButton(parameters._name)) {
                    for (int row = 0; row < numRows; ++row) {
                        value[row] = parameters._defaultValue[row];
                    }
                    if (parameters._defaultEnabledValue) {
                        *enabled = *parameters._defaultEnabledValue;
                    }
                    result = true;
                }
                ImGui::EndDisabled();
            }

            // Label
            if (!parameters._name.empty()) {
                ImGui::SameLine();
                if (enabled) {
                    ImGui::EndDisabled();
                }
                if (parameters._readOnly) {
                    ImGui::EndDisabled();
                }
                AlienGui::Text(TextParameters().text(parameters._name).highlightedSubString(parameters._highlightedSubString));
                if (parameters._readOnly) {
                    ImGui::BeginDisabled();
                }
                if (enabled) {
                    ImGui::BeginDisabled(!(*enabled));
                }
            }

            // Tooltip
            if (parameters._tooltip) {
                if (enabled) {
                    ImGui::EndDisabled();
                }
                AlienGui::HelpMarker(*parameters._tooltip);
                if (enabled) {
                    ImGui::BeginDisabled(!(*enabled));
                }
            }
        }
    }
    if (enabled) {
        ImGui::EndDisabled();
    }
    if (parameters._readOnly) {
        ImGui::EndDisabled();
    }

    // Restore for tiny mode
    if (parameters._tiny) {
        ImGui::GetStyle().GrabMinSize = originalGrabMinSize;
        ImGui::SetWindowFontScale(1.0f);
    }

    ImGui::PopID();
    ImGui::PopID();
    return result;
}

template <typename T>
void AlienGui::BasicInputColorMatrix(
    ExpandedColorMatrixParameters<T> const& parameters,
    T (&value)[MAX_COLORS][MAX_COLORS],
    ColorMatrixDialog<T>& dialog,
    bool* enabled)
{
    ImGui::PushID(parameters._name.c_str());

    if (enabled) {
        ImGui::Checkbox("##cellTypeAttackerNumCellsBonus", enabled);
        if (!(*enabled)) {
            for (int i = 0; i < MAX_COLORS; ++i) {
                for (int j = 0; j < MAX_COLORS; ++j) {
                    value[i][j] = (*parameters._disabledValue)[i][j];
                    value[i][j] = (*parameters._disabledValue)[i][j];
                }
            }
        }
        ImGui::SameLine();
    }

    auto toggleButtonId = ImGui::GetID("expanded");
    auto isExpanded = _expandedColorControlIds.contains(toggleButtonId);
    auto buttonResult = Button(isExpanded ? ICON_FA_MINUS_SQUARE "##toggle" : ICON_FA_PLUS_SQUARE "##toggle");
    if (buttonResult) {
        if (isExpanded) {
            _expandedColorControlIds.erase(toggleButtonId);
        } else {
            _expandedColorControlIds.insert(toggleButtonId);
        }
    }
    auto textWidth = scale(parameters._textWidth);

    ImGui::SameLine();

    if (enabled) {
        ImGui::BeginDisabled(!(*enabled));
    }

    auto contentWidth = ImGui::GetContentRegionAvail().x - textWidth;
    ImGui::BeginGroup();
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.5f, 0.5f));
    if (ImGui::Button("Edit matrix", ImVec2(contentWidth, 0))) {
        dialog.open(parameters, value, [&value](ColorMatrix<T> const& adoptedValue) {
            for (auto const& [valueRow, adoptedRow] : std::views::zip(value, adoptedValue.values)) {
                std::ranges::copy(adoptedRow, std::begin(valueRow));
            }
        });
    }
    ImGui::PopStyleVar();
    if (isExpanded) {
        ExpandedColorMatrix(ExpandedColorMatrixParameters<T>(parameters).width(scaleInverse(contentWidth)).readOnly(true), value);
    }
    ImGui::EndGroup();

    ImGui::SameLine();
    if (parameters._defaultValue) {
        bool changed = false;
        for (int row = 0; row < MAX_COLORS; ++row) {
            for (int col = 0; col < MAX_COLORS; ++col) {
                if (value[row][col] != (*parameters._defaultValue)[row][col]) {
                    changed = true;
                }
            }
        }
        ImGui::BeginDisabled(!changed);
        if (RevertButton(parameters._name)) {
            for (int row = 0; row < MAX_COLORS; ++row) {
                for (int col = 0; col < MAX_COLORS; ++col) {
                    value[row][col] = (*parameters._defaultValue)[row][col];
                }
            }
        }
        ImGui::EndDisabled();
    }

    if (enabled) {
        ImGui::EndDisabled();
    }

    ImGui::SameLine();
    AlienGui::Text(TextParameters().text(parameters._name.c_str()).highlightedSubString(parameters._highlightedSubString));

    if (parameters._tooltip) {
        AlienGui::HelpMarker(*parameters._tooltip);
    }

    dialog.process();

    ImGui::PopID();
}

namespace
{
    template <typename T>
    void ReadOnlyMatrixCell(T value, std::string const& format)
    {
        char text[32];
        snprintf(text, sizeof(text), format.c_str(), value);

        ImGui::SetWindowFontScale(0.8f);
        auto offsetX = std::max(0.0f, (ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text).x) / 2);
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + offsetX);
        ImGui::TextUnformatted(text);
        ImGui::SetWindowFontScale(1.0f);
    }
}

template <typename T>
void AlienGui::ExpandedColorMatrix(ExpandedColorMatrixParameters<T> const& parameters, T (&value)[MAX_COLORS][MAX_COLORS])
{
    auto const& style = ImGui::GetStyle();
    auto readOnly = parameters._readOnly;
    auto width = parameters._width != 0.0f ? scale(parameters._width) : ImGui::GetContentRegionAvail().x;
    auto maxCellSize = scale(parameters._maxCellSize);
    auto showLabels = !readOnly;
    auto rowLabelWidth = showLabels ? ImGui::GetTextLineHeight() + style.ItemSpacing.x : 0.0f;
    auto tableWidth = std::max(width - rowLabelWidth, scale(MinColorMatrixWidth));
    if (maxCellSize > 0) {
        tableWidth = std::min(tableWidth, (MAX_COLORS + 1) * (maxCellSize + 2 * style.CellPadding.x + 1.0f));
    }

    auto slimSliderGrab = false;
    if constexpr (std::is_same<T, bool>()) {
        auto cellSizeLimit = maxCellSize > 0 ? maxCellSize : ImGui::GetFrameHeight();
        auto cellSize = std::min(tableWidth / (MAX_COLORS + 1) - 2 * style.CellPadding.x - 1.0f, cellSizeLimit);
        auto framePaddingY = std::max(0.0f, (cellSize - ImGui::GetFontSize()) / 2);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(style.FramePadding.x, framePaddingY));
    } else {
        slimSliderGrab = !readOnly;
    }
    if (slimSliderGrab) {
        ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, scale(ColorMatrixGrabSize));
    }
    if (readOnly) {
        // The value labels need almost the entire cell, otherwise they are cut off in the last column
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(scale(ReadOnlyCellPadding), style.CellPadding.y));
    }

    ImGui::BeginGroup();

    auto blockStartX = ImGui::GetCursorPosX();
    if (showLabels) {
        auto columnLabelSize = ImGui::CalcTextSize(parameters._columnLabel.c_str());
        ImGui::SetCursorPosX(blockStartX + rowLabelWidth + std::max(0.0f, (tableWidth - columnLabelSize.x) / 2));
        ImGui::TextUnformatted(parameters._columnLabel.c_str());
    }

    auto tableStartPos = ImGui::GetCursorPos();
    ImGui::SetCursorPos({blockStartX + rowLabelWidth, tableStartPos.y});

    if (ImGui::BeginTable(("##" + parameters._name).c_str(), MAX_COLORS + 1, 0, ImVec2(tableWidth, 0))) {
        for (int row = 0; row < MAX_COLORS + 1; ++row) {
            ImGui::PushID(row);
            for (int col = 0; col < MAX_COLORS + 1; ++col) {
                ImGui::PushID(col);
                ImGui::TableNextColumn();
                auto cellWidth = scaleInverse(ImGui::GetContentRegionAvail().x);
                if (col < MAX_COLORS && !readOnly) {
                    cellWidth += 3.0f;
                }
                if (row == 0 && col > 0) {
                    ColorField(parameters._customizationColors[col - 1].toRgbColor(), cellWidth);
                } else if (row > 0 && col == 0) {
                    ColorField(parameters._customizationColors[row - 1].toRgbColor(), cellWidth);
                } else if (row > 0 && col > 0) {
                    if constexpr (std::is_same<T, bool>()) {
                        if (parameters._disableDiagonal && row == col) {
                            ImGui::Dummy({0, ImGui::GetFrameHeight()});
                        } else {
                            auto offsetX = std::max(0.0f, (ImGui::GetContentRegionAvail().x - ImGui::GetFrameHeight()) / 2);
                            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + offsetX);
                            ImGui::BeginDisabled(readOnly);
                            ImGui::Checkbox(("##" + parameters._name).c_str(), &value[row - 1][col - 1]);
                            ImGui::EndDisabled();
                        }
                    } else if (readOnly) {
                        ReadOnlyMatrixCell(value[row - 1][col - 1], parameters._format);
                    } else {
                        if constexpr (std::is_same<T, float>()) {
                            SliderFloat(
                                SliderFloatParameters()
                                    .format(parameters._format)
                                    .width(cellWidth)
                                    .textWidth(0)
                                    .min(parameters._min)
                                    .max(parameters._max)
                                    .logarithmic(parameters._logarithmic),
                                &value[row - 1][col - 1]);
                        }
                        if constexpr (std::is_same<T, int>()) {
                            SliderInt(
                                SliderIntParameters().textWidth(0).min(parameters._min).max(parameters._max).logarithmic(parameters._logarithmic),
                                &value[row - 1][col - 1]);
                        }
                    }
                }
                ImGui::PopID();
            }
            ImGui::TableNextRow();
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    auto tableEndPos = ImGui::GetCursorPos();

    if (showLabels) {
        drawVerticalText(parameters._rowLabel, {blockStartX + ImGui::GetTextLineHeight() / 2, (tableStartPos.y + tableEndPos.y) / 2});
    }

    ImGui::SetCursorPos(tableEndPos);
    ImGui::EndGroup();

    if (readOnly) {
        ImGui::PopStyleVar();
    }
    if (slimSliderGrab) {
        ImGui::PopStyleVar();
    }
    if constexpr (std::is_same<T, bool>()) {
        ImGui::PopStyleVar();
    }
}

template void AlienGui::ExpandedColorMatrix<bool>(ExpandedColorMatrixParameters<bool> const& parameters, bool (&value)[MAX_COLORS][MAX_COLORS]);
template void AlienGui::ExpandedColorMatrix<int>(ExpandedColorMatrixParameters<int> const& parameters, int (&value)[MAX_COLORS][MAX_COLORS]);
template void AlienGui::ExpandedColorMatrix<float>(ExpandedColorMatrixParameters<float> const& parameters, float (&value)[MAX_COLORS][MAX_COLORS]);

// RotateStart, RotationCenter, etc. are taken from https://gist.github.com/carasuca/e72aacadcf6cf8139de46f97158f790f
//>>>>>>>>>>
void AlienGui::RotateStart(ImDrawList* drawList)
{
    _rotationStartIndex = drawList->VtxBuffer.Size;
}

ImVec2 AlienGui::RotationCenter(ImDrawList* drawList)
{
    ImVec2 l(FLT_MAX, FLT_MAX), u(-FLT_MAX, -FLT_MAX);  // Bounds

    const auto& buf = drawList->VtxBuffer;
    for (int i = _rotationStartIndex; i < buf.Size; i++)
        l = ImMin(l, buf[i].pos), u = ImMax(u, buf[i].pos);

    return ImVec2((l.x + u.x) / 2, (l.y + u.y) / 2);  // Or use _ClipRectStack?
}

bool AlienGui::RevertButton(std::string const& id)
{
    auto result = ImGui::Button((ICON_FA_UNDO "##" + id).c_str());
    AlienGui::Tooltip(AlienGui::TooltipParameters().text("Revert changes").hoveredFlags(ImGuiHoveredFlags_None));
    return result;
}

void AlienGui::drawTextWithInfoLabel(
    std::string const& text,
    std::optional<std::string> const& infoLabel,
    std::optional<std::string> const& highlightedSubString)
{
    // Draw main text
    AlienGui::Text(TextParameters().text(text.c_str()).highlightedSubString(highlightedSubString));

    // Draw infoLabel if present, framed
    if (infoLabel) {
        ImGui::SameLine();

        // Draw a visible border rectangle behind the label
        ImVec2 labelPos = ImGui::GetCursorScreenPos();
        ImVec2 labelSize = ImGui::CalcTextSize(infoLabel->c_str());
        auto const& style = ImGui::GetStyle();
        labelPos.y += scale(1.0f);
        labelSize.x += style.FramePadding.x * 2;  // Padding left+right
        labelSize.y += style.FramePadding.y * 2;  // Padding top+bottom
        ImDrawList* drawList = ImGui::GetWindowDrawList();
        ImU32 borderColor = ImGui::GetColorU32(ImGuiCol_Border);
        drawList->AddRect(
            labelPos,
            ImVec2(labelPos.x + labelSize.x, labelPos.y + labelSize.y),
            borderColor,
            4.0f,
            0,
            2.0f  // Thickness
        );
        ImGui::SetCursorScreenPos(ImVec2(labelPos.x + style.FramePadding.x, labelPos.y));
        ImGui::TextDisabled("%s", infoLabel->c_str());
    }
}

namespace
{
    ImVec2 operator-(const ImVec2& l, const ImVec2& r)
    {
        return {l.x - r.x, l.y - r.y};
    }
}

void AlienGui::RotateEnd(float angle, ImDrawList* drawList)
{
    auto center = RotationCenter(drawList);
    float s = sin((-angle + 90.0f) * Const::DegToRad), c = cos((-angle + 90.0f) * Const::DegToRad);
    center = ImRotate(center, s, c) - center;

    auto& buf = drawList->VtxBuffer;
    for (int i = _rotationStartIndex; i < buf.Size; i++) {
        buf[i].pos = ImRotate(buf[i].pos, s, c) - center;
    }
}
//<<<<<<<<<<

int AlienGui::DynamicTableLayout::calcNumColumns(float tableWidth, float columnWidth)
{
    return std::max(toInt(tableWidth / scale(columnWidth)), 1);
}

AlienGui::DynamicTableLayout::DynamicTableLayout(float columnWidth, int maxColumns)
    : _columnWidth(columnWidth)
{
    _numColumns = calcNumColumns(ImGui::GetContentRegionAvail().x, columnWidth);
    if (maxColumns > 0) {
        _numColumns = std::min(_numColumns, maxColumns);
    }
}

bool AlienGui::DynamicTableLayout::begin()
{
    auto result = ImGui::BeginTable("##", _numColumns, /*ImGuiTableFlags_BordersInnerV*/ 0);
    if (result) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
    }
    return result;
}
void AlienGui::DynamicTableLayout::end()
{
    ImGui::EndTable();
}

void AlienGui::DynamicTableLayout::next()
{
    auto currentCol = (++_elementNumber) % _numColumns;
    if (currentCol > 0) {
        ImGui::TableSetColumnIndex(currentCol);
        //AlienGui::VerticalSeparator(ImGui::GetContentRegionAvail().y);
        //ImGui::SameLine();
    } else {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
    }
}

int AlienGui::DynamicTableLayout::getCurrentColumn() const
{
    return _elementNumber % _numColumns;
}

int AlienGui::DynamicTableLayout::getCurrentRow() const
{
    return _elementNumber / _numColumns;
}
