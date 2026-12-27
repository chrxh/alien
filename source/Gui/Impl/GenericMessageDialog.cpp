#include "GenericMessageDialog.h"

#include <algorithm>
#include <map>
#include <utility>

#include <boost/algorithm/string.hpp>

#include <imgui.h>
#include <imgui_internal.h>

#include <Base/AlienExceptions.h>
#include <Base/LoggingService.h>
#include <Base/MarkdownParser.h>
#include <Base/WebLinkHelper.h>

#include "AlienGui.h"
#include "StyleService.h"

namespace
{
    auto constexpr WindowId = "###GenericMessageDialog";
}

void GenericMessageDialog::processIntern()
{
    switch (_dialogType) {
    case DialogType::Information:
        processInformation();
        break;
    case DialogType::YesNo:
        processYesNo();
        break;
    }
}

void GenericMessageDialog::information(std::string const& title, std::string const& message)
{
    _title = title;
    _message = message;
    _markdownMessage.reset();
    _actionText.reset();
    _dialogType = DialogType::Information;
    log(Priority::Important, "message dialog showing: '" + message + "'");

    AlienDialog::open();
    changeTitle(title + WindowId);
}

void GenericMessageDialog::information(std::string const& title, std::vector<PersisterErrorInfo> const& errors)
{
    std::vector<std::string> errorMessages;
    for (auto const& error : errors) {
        errorMessages.emplace_back(error.message);
    }
    GenericMessageDialog::get().information(title, boost::join(errorMessages, "\n\n"));
}

void GenericMessageDialog::markdownInformation(std::string const& title, std::string const& markdownMessage)
{
    information(title, markdownMessage);
    _markdownMessage = MarkdownParser::parse(markdownMessage);
}

void GenericMessageDialog::informationWithAction(
    std::string const& title,
    std::string const& message,
    std::string const& actionText,
    std::function<void()> const& action)
{
    information(title, message);
    _actionText = actionText;
    _execFunction = action;
}

void GenericMessageDialog::yesNo(std::string const& title, std::string const& message, std::function<void()> const& yesFunction)
{
    _title = title;
    _message = message;
    _markdownMessage.reset();
    _actionText.reset();
    _dialogType = DialogType::YesNo;
    _execFunction = yesFunction;

    AlienDialog::open();
    changeTitle(title + WindowId);
}

GenericMessageDialog::GenericMessageDialog()
    : AlienDialog("Message")
{}

void GenericMessageDialog::processInformation()
{
    processMessageText();
    AlienGui::Separator();

    if (_actionText.has_value()) {
        if (AlienGui::ActionButton(AlienGui::ActionButtonParameters().buttonText(*_actionText).transparentBackground(false))) {
            close();
            _execFunction();
        }
        ImGui::SameLine();
    }
    if (AlienGui::Button("OK")) {
        close();
    }
}

void GenericMessageDialog::processYesNo()
{
    processMessageText();
    AlienGui::Separator();

    if (AlienGui::Button("Yes")) {
        close();
        _execFunction();
    }
    ImGui::SameLine();
    if (AlienGui::Button("No")) {
        close();
    }
}

void GenericMessageDialog::processMessageText()
{
    auto messageHeight = std::max(scale(20.0f), ImGui::GetContentRegionAvail().y - scale(50.0f));
    ImGui::BeginChild("MessageText", {0, messageHeight});
    if (_markdownMessage.has_value()) {
        if (auto clickedLink = _markdownRenderer.render(*_markdownMessage, {})) {
            WebLinkHelper::openInBrowser(*clickedLink);
        }
    } else {
        ImGui::TextWrapped("%s", _message.c_str());
    }
    ImGui::EndChild();
}

void showMessageOnMemoryError(void const* caller, std::function<void()> const& func)
{
    ImGuiErrorRecoveryState recoveryState;
    ImGui::ErrorRecoveryStoreState(&recoveryState);
    auto style = ImGui::GetStyle();

    auto errorMessage = catchMemoryError(func);
    if (!errorMessage) {
        return;
    }

    // Closes the windows and resets the styles that the function has left behind
    auto& io = ImGui::GetIO();
    auto isAssertEnabled = std::exchange(io.ConfigErrorRecoveryEnableAssert, false);
    auto isTooltipEnabled = std::exchange(io.ConfigErrorRecoveryEnableTooltip, false);
    ImGui::ErrorRecoveryTryToRecoverState(&recoveryState);
    io.ConfigErrorRecoveryEnableAssert = isAssertEnabled;
    io.ConfigErrorRecoveryEnableTooltip = isTooltipEnabled;
    ImGui::GetStyle() = style;

    static std::map<void const*, int> lastFailedFrameByCaller;
    auto frame = ImGui::GetFrameCount();
    auto [lastFailedFrame, isFirstFailure] = lastFailedFrameByCaller.try_emplace(caller, frame);
    auto isFailingRepeatedly = !isFirstFailure && frame - lastFailedFrame->second <= 1;
    lastFailedFrame->second = frame;
    if (!isFailingRepeatedly) {
        delayedExecution([message = *errorMessage] { showMessage("Error", message); });
    }
}
