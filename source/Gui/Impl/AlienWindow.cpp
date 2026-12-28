#include "AlienWindow.h"

#include <algorithm>
#include <limits>
#include <utility>

#include <imgui_internal.h>

#include <Base/Resources.h>

#include "AlienGui.h"

namespace
{
    auto constexpr TopmostStackingIndex = std::numeric_limits<int>::max();
}

AlienWindow::AlienWindow(
    std::string const& title,
    std::string const& settingsNode,
    bool defaultOn,
    bool maximizable,
    RealVector2D const& defaultPos,
    RealVector2D const& defaultSize,
    RealVector2D const& minSize)
    : _title(title)
    , _settingsNode(settingsNode)
    , _defaultOn(defaultOn)
    , _isMaximizable(maximizable)
    , _defaultPos{scale(defaultPos.x), scale(defaultPos.y)}
    , _defaultSize{scale(defaultSize.x), scale(defaultSize.y)}
    , _minSize{scale(minSize.x), scale(minSize.y)}
{}

void AlienWindow::init()
{
    _on = GlobalSettings::get().getValue(_settingsNode + ".active", _defaultOn);
    _state = static_cast<WindowState>(GlobalSettings::get().getValue(_settingsNode + ".state", toInt(_state)));
    _isFocused = GlobalSettings::get().getValue(_settingsNode + ".is focused", _isFocused);
    auto viewSize = Viewport::get().getViewSize();
    auto defaultPos = RealVector2D{
        std::max(0.0f, std::min(_defaultPos.x, toFloat(viewSize.x) - _defaultSize.x)),
        std::max(0.0f, std::min(_defaultPos.y, toFloat(viewSize.y) - _defaultSize.y))};
    _savedPos.x = GlobalSettings::get().getValue(_settingsNode + ".saved pos.x", defaultPos.x);
    _savedPos.y = GlobalSettings::get().getValue(_settingsNode + ".saved pos.y", defaultPos.y);
    auto correction = WindowController::get().getContentScaleCorrection();
    _savedSize.x = GlobalSettings::get().getValue(_settingsNode + ".saved size.x", _defaultSize.x) * correction;
    _savedSize.y = GlobalSettings::get().getValue(_settingsNode + ".saved size.y", _defaultSize.y) * correction;
    _stackingIndex = GlobalSettings::get().getValue(_settingsNode + ".stacking index", TopmostStackingIndex);
    _windows.emplace_back(this);
    initIntern();
    _savedOn = isOnAfterStartup();
}

void AlienWindow::process()
{
    processBackground();

    // A browser may close the page at any time without a shutdown
    if (Const::IsWebApplication && _savedOn != isOnAfterStartup()) {
        saveIsOn();
    }

    if (!isShown()) {
        return;
    }
    ImGui::PushID(_title.c_str());

    auto const& windowMinSize = ImGui::GetStyle().WindowMinSize;
    _savedWindowMinSize = {windowMinSize.x, windowMinSize.y};

    if (!_stackingOrderRestored && wasShownInPreviousFrame()) {
        restoreStackingOrder();
    }
    if (_bringToFront) {
        _bringToFront = false;
        if (_state == WindowState::Collapsed) {
            ImGui::SetWindowSize(_title.c_str(), {_savedSize.x, _savedSize.y});
            _state = WindowState::Normal;
        }
        ImGui::SetNextWindowFocus();
    }
    auto flags = returnFlagsAndConfigureNextWindow();

    if (ImGui::Begin(_title.c_str(), nullptr, flags)) {
        if (_state == WindowState::Normal) {
            auto windowPos = ImGui::GetWindowPos();
            auto windowSize = ImGui::GetWindowSize();
            _savedPos = {windowPos.x, windowPos.y};
            _savedSize = {windowSize.x, windowSize.y};
        }
        _isFocused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

        processTitlebar();

        if (_state != WindowState::Collapsed) {
            if (ImGui::BeginChild("child")) {
                processIntern();
            }
            ImGui::EndChild();
        }
    }
    ImGui::End();

    ImGui::GetStyle().WindowMinSize.y = _savedWindowMinSize.y;

    ImGui::PopID();
}

bool AlienWindow::isOn() const
{
    return _on;
}

void AlienWindow::setOn(bool value)
{
    _on = value;
    if (value) {
        processActivated();
    }
}

void AlienWindow::bringToFront()
{
    _bringToFront = true;
}

namespace
{
    bool isSubmitted(ImGuiWindow* imGuiWindow)
    {
        return imGuiWindow != nullptr && (imGuiWindow->Active || imGuiWindow->WasActive);
    }
}

void AlienWindow::shutdown()
{
    shutdownIntern();
    auto imGuiWindow = ImGui::FindWindowByName(_title.c_str());
    GlobalSettings::get().setValue(
        _settingsNode + ".stacking index", isSubmitted(imGuiWindow) ? ImGui::FindWindowDisplayIndex(imGuiWindow) : TopmostStackingIndex);
    saveIsOn();
    GlobalSettings::get().setValue(_settingsNode + ".state", toInt(_state));
    GlobalSettings::get().setValue(_settingsNode + ".is focused", _isFocused);
    GlobalSettings::get().setValue(_settingsNode + ".saved pos.x", _savedPos.x);
    GlobalSettings::get().setValue(_settingsNode + ".saved pos.y", _savedPos.y);
    GlobalSettings::get().setValue(_settingsNode + ".saved size.x", _savedSize.x);
    GlobalSettings::get().setValue(_settingsNode + ".saved size.y", _savedSize.y);
}

void AlienWindow::saveIsOn()
{
    _savedOn = isOnAfterStartup();
    GlobalSettings::get().setValue(_settingsNode + ".active", _savedOn);
}

bool AlienWindow::wasShownInPreviousFrame() const
{
    auto imGuiWindow = ImGui::FindWindowByName(_title.c_str());
    return imGuiWindow != nullptr && imGuiWindow->WasActive;
}

void AlienWindow::restoreStackingOrder()
{
    _stackingOrderRestored = true;

    std::vector<AlienWindow*> shownWindows;
    for (auto const& imGuiWindow : ImGui::GetCurrentContext()->Windows) {
        auto findResult = std::ranges::find(_windows, std::string(imGuiWindow->Name), &AlienWindow::_title);
        if (findResult != _windows.end() && isSubmitted(imGuiWindow)) {
            shownWindows.emplace_back(*findResult);
        }
    }
    std::ranges::stable_sort(shownWindows, {}, [](AlienWindow const* window) { return std::pair{window->_stackingIndex, window->_defaultStackingRank}; });
    for (auto const& window : shownWindows) {
        ImGui::FocusWindow(ImGui::FindWindowByName(window->_title.c_str()), ImGuiFocusRequestFlags_UnlessBelowModal);
    }
}

ImGuiWindowFlags AlienWindow::returnFlagsAndConfigureNextWindow()
{
    if (_state == WindowState::Maximized) {
        ImGui::SetNextWindowBgAlpha(Const::MaximizedWindowAlpha * ImGui::GetStyle().Alpha);
        ImGui::SetNextWindowPos({0, ImGui::GetFrameHeight()}, ImGuiCond_Always);
        auto size = toRealVector2D(Viewport::get().getViewSize());
        ImGui::SetNextWindowSize({size.x, size.y - ImGui::GetFrameHeight()}, ImGuiCond_Always);
        return ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar;
    } else if (_state == WindowState::Collapsed) {
        ImGui::SetNextWindowBgAlpha(Const::WindowAlpha * ImGui::GetStyle().Alpha);
        ImGui::GetStyle().WindowMinSize.x = _minSize.x;
        ImGui::GetStyle().WindowMinSize.y = ImGui::GetTextLineHeightWithSpacing() + 1.0f;
        auto titlebarHeight = ImGui::GetTextLineHeightWithSpacing();
        ImGui::SetNextWindowSize({_savedSize.x, titlebarHeight}, ImGuiCond_Always);
        return ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar;
    } else {
        ImGui::SetNextWindowBgAlpha(Const::WindowAlpha * ImGui::GetStyle().Alpha);
        ImGui::SetNextWindowPos({_savedPos.x, _savedPos.y}, ImGuiCond_Once);
        ImGui::SetNextWindowSize({_savedSize.x, _savedSize.y}, ImGuiCond_Once);
        ImGui::GetStyle().WindowMinSize.x = _minSize.x;
        ImGui::GetStyle().WindowMinSize.y = _minSize.y;
        return ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoScrollbar;
    }
}

void AlienWindow::processTitlebar()
{
    drawTitlebarBackground();
    drawTitle();
    processCollapseButton();
    processMaximizeButton();
    processCloseButton();

    auto windowPos = ImGui::GetWindowPos();
    auto titlebarHeight = ImGui::GetTextLineHeightWithSpacing();
    auto const& framePadding = ImGui::GetStyle().FramePadding;
    ImGui::SetCursorScreenPos({windowPos.x + framePadding.x * 2, windowPos.y + titlebarHeight + framePadding.y * 2});
}

void AlienWindow::drawTitlebarBackground()
{
    auto titlebarHeight = ImGui::GetTextLineHeightWithSpacing();
    auto windowPos = ImGui::GetWindowPos();
    auto windowSize = ImGui::GetWindowSize();

    auto bgColor = _state == WindowState::Collapsed || !_isFocused ? ImGui::GetColorU32(ImGuiCol_TitleBgCollapsed) : ImGui::GetColorU32(ImGuiCol_TitleBgActive);
    auto rounding = ImGui::GetStyle().WindowRounding;
    ImGui::GetWindowDrawList()->AddRectFilled(
        windowPos,
        ImVec2(windowPos.x + windowSize.x, windowPos.y + titlebarHeight + 1.0f),
        bgColor,
        rounding,
        ImDrawFlags_RoundCornersTopLeft | ImDrawFlags_RoundCornersTopRight);
}

void AlienWindow::drawTitle()
{
    auto windowPos = ImGui::GetWindowPos();
    auto iconSize = ImGui::GetFontSize();
    ImGui::SetCursorScreenPos(ImVec2(windowPos.x + iconSize + ImGui::GetStyle().FramePadding.x * 3 + 1, windowPos.y + ImGui::GetStyle().FramePadding.y));
    ImGui::TextUnformatted(_title.c_str());
}

void AlienWindow::processCollapseButton()
{
    auto titlebarHeight = ImGui::GetTextLineHeightWithSpacing();
    auto windowPos = ImGui::GetWindowPos();
    auto iconSize = ImGui::GetFontSize();
    auto iconPos = ImVec2(windowPos.x + 4, windowPos.y + (titlebarHeight - iconSize) * 0.5f);
    auto iconCenter = ImVec2(iconPos.x + iconSize * 0.5f, iconPos.y + iconSize * 0.5f);

    // Process interaction field
    ImGui::SetCursorScreenPos(iconPos);
    if (ImGui::InvisibleButton("CollapseButton", ImVec2(iconSize, iconSize))) {
        if (_state == WindowState::Collapsed) {
            ImGui::SetWindowSize({_savedSize.x, _savedSize.y});
            _state = WindowState::Normal;
        } else {
            if (_state == WindowState::Maximized) {
                ImGui::SetWindowPos({_savedPos.x, _savedPos.y});
                ImGui::SetWindowSize({_savedSize.x, _savedSize.y});
            }
            _state = WindowState::Collapsed;
        }
    }

    // Draw background circle
    auto pressed = ImGui::IsItemActive();
    bool hovered = ImGui::IsItemHovered();
    auto drawList = ImGui::GetWindowDrawList();
    auto center = ImVec2(iconPos.x + iconSize * 0.5f, iconPos.y + iconSize * 0.5f);
    if (hovered || pressed) {
        auto bgColor = hovered && pressed ? ImGui::GetColorU32(ImGuiCol_ButtonActive) : ImGui::GetColorU32(ImGuiCol_ButtonHovered);
        auto radius = iconSize * 0.6f;
        drawList->AddCircleFilled(iconCenter, radius, bgColor, 12);
    }

    // Draw icon
    {
        auto color = ImGui::GetColorU32(ImGuiCol_Text);
        auto radius = iconSize * 0.35f;
        if (_state == WindowState::Collapsed) {
            // Triangle pointing right
            drawList->AddTriangleFilled(
                ImVec2(center.x - radius * 0.5f, center.y - radius),
                ImVec2(center.x - radius * 0.5f, center.y + radius),
                ImVec2(center.x + radius, center.y),
                color);
        } else {
            // Triangle pointing down
            drawList->AddTriangleFilled(
                ImVec2(center.x - radius, center.y - radius * 0.5f),
                ImVec2(center.x + radius, center.y - radius * 0.5f),
                ImVec2(center.x, center.y + radius),
                color);
        }
    }
}

void AlienWindow::processMaximizeButton()
{
    if (!_isMaximizable) {
        return;
    }

    auto titlebarHeight = ImGui::GetTextLineHeightWithSpacing();
    auto windowPos = ImGui::GetWindowPos();
    auto windowSize = ImGui::GetWindowSize();
    auto iconSize = ImGui::GetFontSize();
    auto iconPos = RealVector2D{windowPos.x + windowSize.x - scale(24.0f) * 2, windowPos.y + (titlebarHeight - iconSize) * 0.5f};

    if (AlienGui::MaximizeButton(iconPos, iconSize, _state == WindowState::Maximized)) {
        if (_state == WindowState::Maximized) {
            ImGui::SetWindowPos({_savedPos.x, _savedPos.y});
            ImGui::SetWindowSize({_savedSize.x, _savedSize.y});
            _state = WindowState::Normal;
        } else {
            _state = WindowState::Maximized;
        }
    }
}

void AlienWindow::processCloseButton()
{
    auto titlebarHeight = ImGui::GetTextLineHeightWithSpacing();
    auto windowPos = ImGui::GetWindowPos();
    auto windowSize = ImGui::GetWindowSize();
    auto iconSize = ImGui::GetFontSize();
    auto iconPos = RealVector2D{windowPos.x + windowSize.x - scale(24.0f), windowPos.y + (titlebarHeight - iconSize) * 0.5f};

    if (AlienGui::CloseButton(iconPos, iconSize)) {
        _on = false;
    }
}
