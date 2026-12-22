#pragma once

#include <chrono>
#include <functional>
#include <optional>

#include <imgui.h>

#include <Base/Definitions.h>

#include <Data/CellTypeConstants.h>
#include <Data/Colors.h>
#include <Data/EngineConstants.h>
#include <Data/GenomeDesc.h>
#include <Data/PreviewDesc.h>
#include <Data/SimulationParametersTypes.h>

#include "Definitions.h"
#include "StyleService.h"

struct TreeNodeStackElement
{
    float treeNodeStartCursorPosY = 0;
    ImGuiID treeNodeId = 0;
    bool isOpen = false;
};

struct TreeNodeInfo
{
    bool isOpen = false;
    bool openRequested = false;
    std::optional<std::chrono::steady_clock::time_point> startBlinkingTimepoint;
};

class AlienGui
{
public:
    static auto constexpr GroupTextIndent = 8.0f;

    static void HelpMarker(std::string const& text);
    static void WebLink(std::string const& text, std::string const& url, std::optional<std::string> const& tooltip = std::nullopt);
    static void PrivacyPolicyLink(std::string const& tooltip);

    struct SliderFloatParameters
    {
        MEMBER(SliderFloatParameters, std::string, name, "");
        MEMBER(SliderFloatParameters, std::string, id, "");
        MEMBER(SliderFloatParameters, float, min, 0);
        MEMBER(SliderFloatParameters, float, max, 0);
        MEMBER(SliderFloatParameters, std::string, format, "%.3f");
        MEMBER(SliderFloatParameters, bool, logarithmic, false);
        MEMBER(SliderFloatParameters, bool, infinity, false);
        MEMBER(SliderFloatParameters, float, width, 0);
        MEMBER(SliderFloatParameters, float, textWidth, 100);
        MEMBER(SliderFloatParameters, bool, colorDependence, false);
        MEMBER(SliderFloatParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(SliderFloatParameters, bool, readOnly, false);
        MEMBER(SliderFloatParameters, bool, tiny, false);
        MEMBER(SliderFloatParameters, float const*, defaultValue, nullptr);
        MEMBER(SliderFloatParameters, float const*, disabledValue, nullptr);
        MEMBER(SliderFloatParameters, bool const*, defaultEnabledValue, nullptr);
        MEMBER(SliderFloatParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(SliderFloatParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool SliderFloat(SliderFloatParameters const& parameters, float* value, bool* enabled = nullptr, bool* pinned = nullptr);

    struct SliderIntParameters
    {
        MEMBER(SliderIntParameters, std::string, name, "");
        MEMBER(SliderIntParameters, std::string, id, "");
        MEMBER(SliderIntParameters, int, min, 0);
        MEMBER(SliderIntParameters, int, max, 0);
        MEMBER(SliderIntParameters, std::string, format, "%d");
        MEMBER(SliderIntParameters, bool, logarithmic, false);
        MEMBER(SliderIntParameters, bool, infinity, false);
        MEMBER(SliderIntParameters, float, width, 0);
        MEMBER(SliderIntParameters, float, textWidth, 100);
        MEMBER(SliderIntParameters, bool, colorDependence, false);
        MEMBER(SliderIntParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(SliderIntParameters, bool, readOnly, false);
        MEMBER(SliderIntParameters, bool, tiny, false);
        MEMBER(SliderIntParameters, int const*, defaultValue, nullptr);
        MEMBER(SliderIntParameters, int const*, disabledValue, nullptr);
        MEMBER(SliderIntParameters, bool const*, defaultEnabledValue, nullptr);
        MEMBER(SliderIntParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(SliderIntParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool SliderInt(SliderIntParameters const& parameters, int* value, bool* enabled = nullptr, bool* pinned = nullptr);

    struct SliderFloat2Parameters
    {
        MEMBER(SliderFloat2Parameters, std::string, name, "");
        MEMBER(SliderFloat2Parameters, RealVector2D, min, RealVector2D());
        MEMBER(SliderFloat2Parameters, RealVector2D, max, RealVector2D());
        MEMBER(SliderFloat2Parameters, std::string, format, "%.3f");
        MEMBER(SliderFloat2Parameters, float, textWidth, 100);
        MEMBER(SliderFloat2Parameters, std::optional<RealVector2D>, defaultValue, std::nullopt);
        MEMBER(SliderFloat2Parameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(SliderFloat2Parameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(SliderFloat2Parameters, std::optional<std::function<bool(void)>>, getMousePickerEnabledFunc, std::nullopt);
        MEMBER(SliderFloat2Parameters, std::optional<std::function<void(bool)>>, setMousePickerEnabledFunc, std::nullopt);
        MEMBER(SliderFloat2Parameters, std::optional<std::function<std::optional<RealVector2D>(void)>>, getMousePickerPositionFunc, std::nullopt);
    };
    static bool SliderFloat2(SliderFloat2Parameters const& parameters, float& valueX, float& valueY);

    struct SliderInputFloatParameters
    {
        MEMBER(SliderInputFloatParameters, std::string, name, "");
        MEMBER(SliderInputFloatParameters, std::string, id, "");
        MEMBER(SliderInputFloatParameters, float, min, 0);
        MEMBER(SliderInputFloatParameters, float, max, 0);
        MEMBER(SliderInputFloatParameters, float, textWidth, 100);
        MEMBER(SliderInputFloatParameters, float, inputWidth, 50);
        MEMBER(SliderInputFloatParameters, std::string, format, "%.3f");
    };
    static void SliderInputFloat(SliderInputFloatParameters const& parameters, float& value);

    struct InputIntParameters
    {
        MEMBER(InputIntParameters, std::string, name, "");
        MEMBER(InputIntParameters, float, textWidth, 100);
        MEMBER(InputIntParameters, std::optional<int>, defaultValue, std::nullopt);
        MEMBER(InputIntParameters, bool, infinity, false);
        MEMBER(InputIntParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(InputIntParameters, std::optional<int>, disabledValue, std::nullopt);
        MEMBER(InputIntParameters, bool, readOnly, false);
        MEMBER(InputIntParameters, std::optional<std::string>, infoLabel, std::nullopt);
    };
    static bool InputInt(InputIntParameters const& parameters, int& value, bool* enabled = nullptr);
    static bool InputOptionalInt(InputIntParameters const& parameters, std::optional<int>& value);

    struct InputFloatParameters
    {
        MEMBER(InputFloatParameters, std::string, name, "");
        MEMBER(InputFloatParameters, std::string, id, "");
        MEMBER(InputFloatParameters, float, step, 1.0f);
        MEMBER(InputFloatParameters, std::string, format, "%.3f");
        MEMBER(InputFloatParameters, float, textWidth, 100.0f);
        MEMBER(InputFloatParameters, std::optional<float>, defaultValue, std::nullopt);
        MEMBER(InputFloatParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(InputFloatParameters, bool, readOnly, false);
        MEMBER(InputFloatParameters, std::optional<std::string>, infoLabel, std::nullopt);
    };
    static bool InputFloat(InputFloatParameters const& parameters, float& value);
    static bool InputOptionalFloat(InputFloatParameters const& parameters, std::optional<float>& value);

    struct InputFloat2Parameters
    {
        MEMBER(InputFloat2Parameters, std::string, name, "");
        MEMBER(InputFloat2Parameters, std::string, format, "%.3f");
        MEMBER(InputFloat2Parameters, float, textWidth, 100);
        MEMBER(InputFloat2Parameters, std::optional<float>, defaultValue1, std::nullopt);
        MEMBER(InputFloat2Parameters, std::optional<float>, defaultValue2, std::nullopt);
        MEMBER(InputFloat2Parameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(InputFloat2Parameters, bool, readOnly, false);
    };
    static void InputFloat2(InputFloat2Parameters const& parameters, float& value1, float& value2);

    static bool ColorField(uint32_t cellColor, float width = 0, float height = 0);

    template <typename T>
    struct ExpandedColorMatrixParameters
    {
        MEMBER(ExpandedColorMatrixParameters, std::string, name, "");
        MEMBER(ExpandedColorMatrixParameters, T, min, static_cast<T>(0));
        MEMBER(ExpandedColorMatrixParameters, T, max, static_cast<T>(0));
        MEMBER(ExpandedColorMatrixParameters, bool, logarithmic, false);
        MEMBER(ExpandedColorMatrixParameters, std::string, format, "%.2f");
        MEMBER(ExpandedColorMatrixParameters, float, textWidth, 100);
        MEMBER(ExpandedColorMatrixParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(ExpandedColorMatrixParameters, std::optional<std::vector<std::vector<T>>>, defaultValue, std::nullopt);
        MEMBER(ExpandedColorMatrixParameters, std::optional<std::vector<std::vector<T>>>, disabledValue, std::nullopt);
        MEMBER(ExpandedColorMatrixParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(ExpandedColorMatrixParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(ExpandedColorMatrixParameters, std::string, rowLabel, "[cell color]");
        MEMBER(ExpandedColorMatrixParameters, std::string, columnLabel, "[target cell color]");
        MEMBER(ExpandedColorMatrixParameters, bool, disableDiagonal, false);
        MEMBER(ExpandedColorMatrixParameters, float, width, 0);
        MEMBER(ExpandedColorMatrixParameters, float, maxCellSize, 0);
        MEMBER(ExpandedColorMatrixParameters, bool, readOnly, false);
    };
    template <typename T>
    static void ExpandedColorMatrix(ExpandedColorMatrixParameters<T> const& parameters, T (&value)[MAX_COLORS][MAX_COLORS]);

    struct CheckboxColorMatrixParameters
    {
        MEMBER(CheckboxColorMatrixParameters, std::string, name, "");
        MEMBER(CheckboxColorMatrixParameters, float, textWidth, 100);
        MEMBER(CheckboxColorMatrixParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(CheckboxColorMatrixParameters, std::optional<std::vector<std::vector<bool>>>, defaultValue, std::nullopt);
        MEMBER(CheckboxColorMatrixParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(CheckboxColorMatrixParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(CheckboxColorMatrixParameters, std::string, rowLabel, "[cell color]");
        MEMBER(CheckboxColorMatrixParameters, std::string, columnLabel, "[target cell color]");
        MEMBER(CheckboxColorMatrixParameters, bool, disableDiagonal, false);
    };
    static void CheckboxColorMatrix(CheckboxColorMatrixParameters const& parameters, bool (&value)[MAX_COLORS][MAX_COLORS], ColorMatrixDialog<bool>& dialog);

    struct InputIntColorMatrixParameters
    {
        MEMBER(InputIntColorMatrixParameters, std::string, name, "");
        MEMBER(InputIntColorMatrixParameters, int, min, 0);
        MEMBER(InputIntColorMatrixParameters, int, max, 0);
        MEMBER(InputIntColorMatrixParameters, bool, logarithmic, false);
        MEMBER(InputIntColorMatrixParameters, float, textWidth, 100);
        MEMBER(InputIntColorMatrixParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(InputIntColorMatrixParameters, std::optional<std::vector<std::vector<int>>>, defaultValue, std::nullopt);
        MEMBER(InputIntColorMatrixParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(InputIntColorMatrixParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static void InputIntColorMatrix(InputIntColorMatrixParameters const& parameters, int (&value)[MAX_COLORS][MAX_COLORS], ColorMatrixDialog<int>& dialog);

    struct InputFloatColorMatrixParameters
    {
        MEMBER(InputFloatColorMatrixParameters, std::string, name, "");
        MEMBER(InputFloatColorMatrixParameters, float, min, 0);
        MEMBER(InputFloatColorMatrixParameters, float, max, 0);
        MEMBER(InputFloatColorMatrixParameters, bool, logarithmic, false);
        MEMBER(InputFloatColorMatrixParameters, std::string, format, "%.2f");
        MEMBER(InputFloatColorMatrixParameters, float, textWidth, 100);
        MEMBER(InputFloatColorMatrixParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(InputFloatColorMatrixParameters, std::optional<std::vector<std::vector<float>>>, defaultValue, std::nullopt);
        MEMBER(InputFloatColorMatrixParameters, std::optional<std::vector<std::vector<float>>>, disabledValue, std::nullopt);
        MEMBER(InputFloatColorMatrixParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(InputFloatColorMatrixParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static void InputFloatColorMatrix(
        InputFloatColorMatrixParameters const& parameters,
        float (&value)[MAX_COLORS][MAX_COLORS],
        ColorMatrixDialog<float>& dialog,
        bool* enabled = nullptr);

    struct InputTextParameters
    {
        MEMBER(InputTextParameters, std::string, name, "");
        MEMBER(InputTextParameters, std::string, hint, "");
        MEMBER(InputTextParameters, float, width, 0);
        MEMBER(InputTextParameters, float, textWidth, 100);
        MEMBER(InputTextParameters, bool, monospaceFont, false);
        MEMBER(InputTextParameters, bool, bold, false);
        MEMBER(InputTextParameters, bool, readOnly, false);
        MEMBER(InputTextParameters, bool, password, false);
        MEMBER(InputTextParameters, bool, folderButton, false);
        MEMBER(InputTextParameters, std::optional<std::function<std::string()>>, generateValueFunc, std::nullopt);
        MEMBER(InputTextParameters, std::optional<std::string>, defaultValue, std::nullopt);
        MEMBER(InputTextParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(InputTextParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool InputText(InputTextParameters const& parameters, char* buffer, int bufferSize);
    static bool InputText(InputTextParameters const& parameters, std::string& text);

    struct InputFilterParameters
    {
        MEMBER(InputFilterParameters, float, width, 0);
        MEMBER(InputFilterParameters, std::string, hint, "Filter (case insensitive)");
    };
    static bool InputFilter(InputFilterParameters const& parameters, std::string& filter);
    static float CalcInputFilterWidth(InputFilterParameters const& parameters);

    struct InputTextMultilineParameters
    {
        MEMBER(InputTextMultilineParameters, std::string, name, "");
        MEMBER(InputTextMultilineParameters, std::string, hint, "");
        MEMBER(InputTextMultilineParameters, float, textWidth, 100);
        MEMBER(InputTextMultilineParameters, float, height, 100.0f);
        MEMBER(InputTextMultilineParameters, bool, readOnly, false);
        MEMBER(InputTextMultilineParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool InputTextMultiline(InputTextMultilineParameters const& parameters, std::string& text);

    struct ComboParameters
    {
        MEMBER(ComboParameters, std::string, name, "");
        MEMBER(ComboParameters, float, textWidth, 100);
        MEMBER(ComboParameters, bool, readOnly, false);
        MEMBER(ComboParameters, std::optional<int>, defaultValue, std::nullopt);
        MEMBER(ComboParameters, bool const*, defaultEnabledValue, nullptr);
        MEMBER(ComboParameters, std::vector<std::string>, values, std::vector<std::string>());
        MEMBER(ComboParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(ComboParameters, std::optional<std::string>, infoLabel, std::nullopt);
    };
    static bool Combo(ComboParameters& parameters, int& value, bool* enabled = nullptr);
    static bool ComboOptional(ComboParameters& parameters, std::optional<int>& value, bool* enabled = nullptr);

    struct SwitcherParameters
    {
        MEMBER(SwitcherParameters, std::string, name, "");
        MEMBER(SwitcherParameters, float, width, 0);
        MEMBER(SwitcherParameters, float, textWidth, 100);
        MEMBER(SwitcherParameters, bool, readOnly, false);
        MEMBER(SwitcherParameters, bool, colorDependence, false);
        MEMBER(SwitcherParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(SwitcherParameters, std::optional<int>, defaultValue, std::nullopt);
        MEMBER(SwitcherParameters, int const*, defaultValues, nullptr);
        MEMBER(SwitcherParameters, std::vector<std::string>, values, std::vector<std::string>());
        MEMBER(SwitcherParameters, std::optional<int>, disabledValue, std::nullopt);
        MEMBER(SwitcherParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(SwitcherParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool Switcher(SwitcherParameters& parameters, int* value, bool* enabled = nullptr);

    struct ComboColorParameters
    {
        MEMBER(ComboColorParameters, std::string, name, "");
        MEMBER(ComboColorParameters, float, width, 0);
        MEMBER(ComboColorParameters, float, textWidth, 100);
        MEMBER(ComboColorParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(ComboColorParameters, bool, readOnly, false);
        MEMBER(ComboColorParameters, std::optional<int>, defaultValue, std::nullopt);
        MEMBER(ComboColorParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool ComboColor(ComboColorParameters const& parameters, int& value, bool* enabled = nullptr);
    static bool ComboOptionalColor(ComboColorParameters const& parameters, std::optional<int>& value);

    struct InputColorTransitionParameters
    {
        MEMBER(InputColorTransitionParameters, std::string, name, "");
        MEMBER(InputColorTransitionParameters, int, color, 0);
        MEMBER(InputColorTransitionParameters, float, textWidth, 100);
        MEMBER(InputColorTransitionParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(InputColorTransitionParameters, int, min, 1);
        MEMBER(InputColorTransitionParameters, int, max, 10000000);
        MEMBER(InputColorTransitionParameters, bool, logarithmic, false);
        MEMBER(InputColorTransitionParameters, bool, infinity, false);
        MEMBER(InputColorTransitionParameters, std::optional<int>, defaultTargetColor, std::nullopt);
        MEMBER(InputColorTransitionParameters, std::optional<int>, defaultTransitionAge, std::nullopt);
        MEMBER(InputColorTransitionParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(InputColorTransitionParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static void InputColorTransition(InputColorTransitionParameters const& parameters, int sourceColor, int& targetColor, int& transitionAge);

    struct InputDigestionRulesParameters
    {
        MEMBER(InputDigestionRulesParameters, std::string, name, "");
        MEMBER(InputDigestionRulesParameters, float, textWidth, 100);
        MEMBER(InputDigestionRulesParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(InputDigestionRulesParameters, std::optional<DigestionRules>, defaultValue, std::nullopt);
        MEMBER(InputDigestionRulesParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(InputDigestionRulesParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static void InputDigestionRules(InputDigestionRulesParameters const& parameters, DigestionRules& value, DigestionRulesDialog& dialog);

    struct CheckboxParameters
    {
        MEMBER(CheckboxParameters, std::string, name, "");
        MEMBER(CheckboxParameters, float, textWidth, 100);
        MEMBER(CheckboxParameters, bool, colorDependence, false);
        MEMBER(CheckboxParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(CheckboxParameters, bool const*, defaultValue, nullptr);
        MEMBER(CheckboxParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(CheckboxParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool Checkbox(CheckboxParameters const& parameters, bool* value);

    struct MultiCheckboxesParameters
    {
        MEMBER(MultiCheckboxesParameters, std::string, name, "");
        MEMBER(MultiCheckboxesParameters, float, textWidth, 100);
        MEMBER(MultiCheckboxesParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool MultiCheckboxes(MultiCheckboxesParameters const& parameters, bool& value1, bool& value2, bool& value3, bool& value4);

    struct ColorCheckboxesParameters
    {
        MEMBER(ColorCheckboxesParameters, std::string, name, "");
        MEMBER(ColorCheckboxesParameters, float, textWidth, 100);
        MEMBER(ColorCheckboxesParameters, ColorVector<FloatColorRGB>, customizationColors, getDefaultCustomizationColorVector());
        MEMBER(ColorCheckboxesParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool ColorCheckboxes(ColorCheckboxesParameters const& parameters, int& value);

    struct ToggleButtonParameters
    {
        MEMBER(ToggleButtonParameters, std::string, name, "");
        MEMBER(ToggleButtonParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool ToggleButton(ToggleButtonParameters const& parameters, bool& value);

    struct ChoiceBarParameters
    {
        MEMBER(ChoiceBarParameters, std::vector<std::string>, values, std::vector<std::string>());
        MEMBER(ChoiceBarParameters, float, height, 30.0f);
    };
    static bool ChoiceBar(ChoiceBarParameters const& parameters, int& value);  // Spans the available width

    struct SelectableButtonParameters
    {
        MEMBER(SelectableButtonParameters, std::string, name, "");
        MEMBER(SelectableButtonParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(SelectableButtonParameters, float, width, 0);
    };
    static bool SelectableButton(SelectableButtonParameters const& parameters, bool& value);

    enum class TextStyle
    {
        Normal,
        Bold,
        Monospace,
        Decent
    };

    struct TextParameters
    {
        MEMBER(TextParameters, std::string, text, "");
        MEMBER(TextParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(TextParameters, TextStyle, style, TextStyle::Normal);
        MEMBER(TextParameters, bool, rightAligned, false);
        MEMBER(TextParameters, bool, truncate, false);
    };
    static void Text(TextParameters const& parameters);
    static void Text(std::string const& text);
    static void Timestamp(std::chrono::system_clock::time_point const& timePoint);

    struct SmallIconParameters
    {
        MEMBER(SmallIconParameters, std::string, icon, "");
        MEMBER(SmallIconParameters, RealVector2D, pos, RealVector2D());
        MEMBER(SmallIconParameters, ImColor, color, Const::TextBaseColor);
    };
    static void SmallIcon(SmallIconParameters const& parameters);

    static void AddTextWithSubpixelAccuracy(
        ImDrawList* drawList,
        ImFont* font,
        float fontSize,
        ImVec2 const& pos,
        ImU32 color,
        char const* textBegin,
        char const* textEnd = nullptr);

    static void BeginMenuBar();
    static void BeginMenu(std::string const& text, bool& toggled, float focus = true);
    struct MenuItemParameters
    {
        MEMBER(MenuItemParameters, std::string, name, "");
        MEMBER(MenuItemParameters, bool, keyCtrl, false);
        MEMBER(MenuItemParameters, bool, keyAlt, false);
        MEMBER(MenuItemParameters, std::optional<ImGuiKey>, key, std::nullopt);
        MEMBER(MenuItemParameters, bool, disabled, false);
        MEMBER(MenuItemParameters, bool, selected, false);
        MEMBER(MenuItemParameters, bool, closeMenuWhenItemClicked, true);
        MEMBER(MenuItemParameters, bool, shortcutOnly, false);  // Not shown in the menu
    };
    static void MenuItem(MenuItemParameters const& parameters, std::function<void()> const& action);
    static void MenuSeparator();
    static void EndMenu();
    static void MenuShutdownButton(std::function<void()> const& action);
    static void EndMenuBar();
    static bool IsMenuBarVisible();

    struct ColorButtonParameters
    {
        MEMBER(ColorButtonParameters, std::string, name, "");
        MEMBER(ColorButtonParameters, float, textWidth, 100);
        MEMBER(ColorButtonParameters, std::optional<FloatColorRGB>, defaultValue, std::nullopt);
        MEMBER(ColorButtonParameters, std::optional<bool>, defaultEnabledValue, std::nullopt);
        MEMBER(ColorButtonParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(ColorButtonParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static void ColorButton(ColorButtonParameters const& parameters, FloatColorRGB& color, bool* enabled = nullptr);

    struct ColorVectorButtonsParameters
    {
        MEMBER(ColorVectorButtonsParameters, std::string, name, "");
        MEMBER(ColorVectorButtonsParameters, float, textWidth, 100);
        MEMBER(ColorVectorButtonsParameters, std::optional<ColorVector<FloatColorRGB>>, defaultValue, std::nullopt);
        MEMBER(ColorVectorButtonsParameters, std::optional<ColorVector<FloatColorRGB>>, builtinDefaultValue, std::nullopt);
        MEMBER(ColorVectorButtonsParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
        MEMBER(ColorVectorButtonsParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static void ColorVectorButtons(ColorVectorButtonsParameters const& parameters, FloatColorRGB* colors);

    static void MoveTickLeft();
    static void MoveTickUp();
    static void Separator();

    struct MovableHorizontalSeparatorParameters
    {
        MEMBER(MovableHorizontalSeparatorParameters, bool, additive, true);
    };
    static void MovableHorizontalSeparator(MovableHorizontalSeparatorParameters const& parameters, float& height);

    struct MovableVerticalSeparatorParameters
    {
        MEMBER(MovableVerticalSeparatorParameters, bool, additive, true);
        MEMBER(MovableVerticalSeparatorParameters, float, bottomSpace, 0);
    };
    static void MovableVerticalSeparator(MovableVerticalSeparatorParameters const& parameters, float& width);

    struct GroupParameters
    {
        MEMBER(GroupParameters, std::string, text, "");
        MEMBER(GroupParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(GroupParameters, bool, highlighted, false);
        MEMBER(GroupParameters, bool, expandButton, false);
    };
    // Returns true if the expand button has been clicked
    static bool Group(GroupParameters const& parameters);

    struct ListBoxParameters
    {
        MEMBER(ListBoxParameters, std::vector<std::string>, items, std::vector<std::string>());
        MEMBER(ListBoxParameters, float, height, 0);  // 0 = auto-size based on items
        MEMBER(ListBoxParameters, float, width, 0);   // 0 = use remaining width
    };
    static void ListBox(ListBoxParameters const& parameters);

    struct ToolbarItemParameters
    {
        MEMBER(ToolbarItemParameters, std::string, icon, std::string());
        MEMBER(ToolbarItemParameters, std::optional<std::string>, secondIcon, std::nullopt);
        MEMBER(ToolbarItemParameters, RealVector2D, secondIconOffset, (RealVector2D{25.0f, 25.0f}));
        MEMBER(ToolbarItemParameters, float, secondIconScale, 0.5f);
        MEMBER(ToolbarItemParameters, std::string, name, std::string());
        MEMBER(ToolbarItemParameters, std::optional<std::string>, tooltip, std::nullopt);
        MEMBER(ToolbarItemParameters, bool, disabled, false);
        MEMBER(ToolbarItemParameters, bool, selected, false);
        MEMBER(ToolbarItemParameters, std::function<void()>, action, std::function<void()>());
    };
    struct ToolbarItem
    {
        static ToolbarItem createButton(ToolbarItemParameters const& parameters);
        static ToolbarItem createSeparator();

        bool _isSeparator = false;
        ToolbarItemParameters _parameters;
    };
    struct ToolbarParameters
    {
        MEMBER(ToolbarParameters, std::string, id, std::string("Toolbar"));
        MEMBER(ToolbarParameters, std::function<void()>, trailing, std::function<void()>());
        MEMBER(ToolbarParameters, float, trailingWidth, 0.0f);
        MEMBER(ToolbarParameters, bool, trailingAsButton, false);
        MEMBER(ToolbarParameters, bool, bottomSeparator, true);
    };
    static void Toolbar(ToolbarParameters const& parameters, std::vector<ToolbarItem> const& items);
    static float CalcToolbarWidth(std::vector<ToolbarItem> const& items);
    static float CalcToolbarHeight();

    static void PushFloatingCardStyle(float padding);
    static void PopFloatingCardStyle();

    struct ChipParameters
    {
        MEMBER(ChipParameters, std::string, text, std::string());
        MEMBER(ChipParameters, ImColor, textColor, Const::TextDimColor);
        MEMBER(ChipParameters, std::optional<ImColor>, backgroundColor, std::nullopt);
        MEMBER(ChipParameters, std::optional<ImColor>, dotColor, std::nullopt);
        MEMBER(ChipParameters, float, dotSize, 6.0f);
        MEMBER(ChipParameters, std::optional<float>, spacing, std::nullopt);
    };
    static void Chip(ChipParameters const& parameters);

    static void VerticalSeparator(float height = 23.0f);
    static bool Button(std::string const& text, float size = 0);
    static bool CollapseButton(bool collapsed);
    static bool MaximizeButton(RealVector2D const& pos, float iconSize, bool maximized);
    static bool CloseButton(RealVector2D const& pos, float iconSize);

    enum class TreeNodeRank
    {
        Low,
        Default,
        High
    };
    struct TreeNodeParameters
    {
        MEMBER(TreeNodeParameters, std::string, name, "");
        MEMBER(TreeNodeParameters, TreeNodeRank, rank, TreeNodeRank::Default);
        MEMBER(TreeNodeParameters, bool, defaultOpen, true);
        MEMBER(TreeNodeParameters, bool, startBlinking, false);
        MEMBER(TreeNodeParameters, bool, enableBlinking, false);
        MEMBER(TreeNodeParameters, std::optional<std::string>, highlightedSubString, std::nullopt);
    };
    static bool BeginTreeNode(TreeNodeParameters const& parameters, bool* expandButtonClicked = nullptr);  // Returns true if the tree node is open.
    static void EndTreeNode();

    enum class TabBarStyle
    {
        Document,
        Group
    };
    struct TabBarParameters
    {
        MEMBER(TabBarParameters, std::string, id, std::string());
        MEMBER(TabBarParameters, TabBarStyle, style, TabBarStyle::Document);
        MEMBER(TabBarParameters, bool, reorderable, false);
        MEMBER(TabBarParameters, bool, autoSelectNewTabs, false);
    };
    static bool BeginTabBar(TabBarParameters const& parameters);
    static void EndTabBar();

    struct TabBadgeParameters
    {
        MEMBER(TabBadgeParameters, std::string, text, std::string());
        MEMBER(TabBadgeParameters, ImColor, color, Const::WarningColor);
        MEMBER(TabBadgeParameters, std::string, icon, std::string());
        MEMBER(TabBadgeParameters, std::optional<ImColor>, iconColor, std::nullopt);
        MEMBER(TabBadgeParameters, bool, smallIcon, true);
        MEMBER(TabBadgeParameters, std::optional<float>, markerRadius, std::nullopt);  // Draws a filled circle in front of the text instead of the icon
    };
    struct TabItemParameters
    {
        MEMBER(TabItemParameters, std::string, name, std::string());
        MEMBER(TabItemParameters, std::string, id, std::string());  // Keeps the tab alive when its name changes
        MEMBER(TabItemParameters, bool, selected, false);
        MEMBER(TabItemParameters, bool*, open, nullptr);
        MEMBER(TabItemParameters, std::optional<ImColor>, markerColor, std::nullopt);
        MEMBER(TabItemParameters, std::vector<TabBadgeParameters>, badges, {});
        MEMBER(TabItemParameters, std::optional<float>, badgeSpacing, std::nullopt);
        MEMBER(TabItemParameters, bool, clipBadges, false);
        MEMBER(TabItemParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool BeginTabItem(TabItemParameters const& parameters);
    static void EndTabItem();

    struct TrailingTabButtonParameters
    {
        MEMBER(TrailingTabButtonParameters, std::string, text, std::string());
        MEMBER(TrailingTabButtonParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool TrailingTabButton(TrailingTabButtonParameters const& parameters);

    // Convenience method
    static void TabBar(TabBarParameters const& parameters, std::vector<TabItemParameters> const& items, int& selectedIndex);

    struct ButtonParameters
    {
        MEMBER(ButtonParameters, std::string, buttonText, "");
        MEMBER(ButtonParameters, std::string, name, "");
        MEMBER(ButtonParameters, float, textWidth, 100);
        MEMBER(ButtonParameters, bool, showDisabledRevertButton, false);
        MEMBER(ButtonParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool Button(ButtonParameters const& parameters);

    struct ActionButtonParameters
    {
        MEMBER(ActionButtonParameters, std::string, buttonText, "");
        MEMBER(ActionButtonParameters, std::optional<std::string>, smallIcon, std::nullopt);  // In front of the text
        MEMBER(ActionButtonParameters, bool, highlighted, false);
        MEMBER(ActionButtonParameters, std::optional<ImColor>, textColor, std::nullopt);
        MEMBER(ActionButtonParameters, bool, frame, false);
        MEMBER(ActionButtonParameters, bool, transparentBackground, true);
        MEMBER(ActionButtonParameters, std::optional<std::string>, tooltip, std::nullopt);
    };
    static bool ActionButton(ActionButtonParameters const& parameters);
    static float CalcActionButtonWidth(ActionButtonParameters const& parameters);

    struct SpinnerParameters
    {
        MEMBER(SpinnerParameters, RealVector2D, pos, RealVector2D());
    };
    static void Spinner(SpinnerParameters const& parameters);

    struct StatusBarParameters
    {
        MEMBER(StatusBarParameters, std::vector<std::string>, infoItems, {});
        MEMBER(StatusBarParameters, std::optional<std::string>, warningItem, std::nullopt);
        MEMBER(StatusBarParameters, std::optional<std::string>, warningTooltip, std::nullopt);
        MEMBER(StatusBarParameters, std::optional<std::function<void()>>, warningClickedFunc, std::nullopt);
    };
    static void StatusBar(StatusBarParameters const& parameters);

    struct TooltipParameters
    {
        MEMBER(TooltipParameters, std::string, text, "");
        MEMBER(TooltipParameters, std::optional<std::function<std::string()>>, textFunc, std::nullopt);
        MEMBER(TooltipParameters, std::optional<std::function<void()>>, contentFunc, std::nullopt);
        MEMBER(TooltipParameters, bool, delay, true);
        MEMBER(TooltipParameters, ImGuiHoveredFlags, hoveredFlags, ImGuiHoveredFlags_AllowWhenDisabled);
    };
    static void Tooltip(TooltipParameters const& parameters);

    static void ConvertRGBtoHSV(uint32_t rgb, float& h, float& s, float& v);

    static void BeginIndent();
    static void EndIndent();

    struct SignalMemoryEditorParameters
    {
        MEMBER(SignalMemoryEditorParameters, float, textWidth, 100);
    };
    static void SignalMemoryEditor(SignalMemoryEditorParameters const& parameters, std::vector<SignalEntryGenomeDesc>& entries);

    static void DisabledField();

    static bool
    TableRowSelectable(std::string const& id, bool selected, ImGuiSelectableFlags flags = ImGuiSelectableFlags_None, RealVector2D const& size = RealVector2D());
    static bool TableRowSelectable(
        std::string const& id,
        bool* selected,
        ImGuiSelectableFlags flags = ImGuiSelectableFlags_None,
        RealVector2D const& size = RealVector2D());
    static bool TableRowTreeNode(std::string const& id, std::string const& text, ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_None);

    class DynamicTableLayout
    {
    public:
        static int calcNumColumns(float tableWidth, float columnWidth);

        DynamicTableLayout(float columnWidth, int maxColumns = 0);

        bool begin();
        void end();
        void next();

        int getCurrentColumn() const;
        int getCurrentRow() const;

    private:
        float _columnWidth = 0;
        int _numColumns = 0;
        int _elementNumber = 0;
    };

    static void RotateStart(ImDrawList* drawList);
    static void RotateEnd(float angle, ImDrawList* drawList);

private:
    template <typename Parameter, typename T>
    static bool BasicSlider(Parameter const& parameters, T* value, bool* enabled, bool* pinned);

    template <typename T>
    static void BasicInputColorMatrix(
        ExpandedColorMatrixParameters<T> const& parameters,
        T (&value)[MAX_COLORS][MAX_COLORS],
        ColorMatrixDialog<T>& dialog,
        bool* enabled = nullptr);

    //static bool BeginTable(std::string const& id, int column, ImGuiTableFlags flags = 0, RealVector2D size = RealVector2D(0.0f, 0.0f));
    //static void EndTable();

    static ImVec2 RotationCenter(ImDrawList* drawList);

    static bool RevertButton(std::string const& id);

private:
    static void drawTextWithInfoLabel(
        std::string const& text,
        std::optional<std::string> const& infoLabel = std::nullopt,
        std::optional<std::string> const& highlightedSubString = std::nullopt);

    static std::unordered_map<unsigned int, TreeNodeInfo> _treeNodeInfoById;
    static std::unordered_map<std::string, bool> _savedTreeNodeStatesByName;
    static std::vector<unsigned int> _treeNodeIdStack;

    static std::vector<TabBarStyle> _tabBarStyleStack;
    static std::unordered_map<unsigned int, int> _selectedTabIndexByTabBarId;

    static std::unordered_set<unsigned int> _expandedColorControlIds;

    static int _rotationStartIndex;

    static std::unordered_map<unsigned int, int> _signalMemorySelection;

    static bool _menuBarVisible;
    static bool* _menuButtonToggled;
    static bool _menuButtonToToggle;
};
