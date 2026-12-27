#pragma once

#include <functional>
#include <optional>

#include <Base/MarkdownDocument.h>
#include <Base/Singleton.h>

#include <Engine/Interface/Definitions.h>

#include <Persister/Interface/PersisterErrorInfo.h>

#include "AlienDialog.h"
#include "Definitions.h"
#include "MainLoopEntity.h"
#include "MarkdownRenderer.h"

class GenericMessageDialog : public AlienDialog
{
    MAKE_SINGLETON_NO_DEFAULT_CONSTRUCTION(GenericMessageDialog);

public:
    void information(std::string const& title, std::string const& message);
    void information(std::string const& title, std::vector<PersisterErrorInfo> const& errors);
    void markdownInformation(std::string const& title, std::string const& markdownMessage);
    void informationWithAction(std::string const& title, std::string const& message, std::string const& actionText, std::function<void()> const& action);
    void yesNo(std::string const& title, std::string const& message, std::function<void()> const& yesFunction);

private:
    GenericMessageDialog();

    void open() override {}
    void processIntern() override;

    void processInformation();
    void processYesNo();
    void processMessageText();

    enum class DialogType
    {
        Information,
        YesNo
    };
    DialogType _dialogType = DialogType::Information;
    std::string _title;
    std::string _message;
    std::optional<MarkdownDocument> _markdownMessage;
    MarkdownRenderer _markdownRenderer;
    std::optional<std::string> _actionText;
    std::function<void()> _execFunction;
};

inline void showMessage(std::string const& title, std::string const& message)
{
    GenericMessageDialog::get().information(title, message);
}

// Shows a message if the memory does not suffice for the given function. A caller that fails in every frame leads to only one message.
// Must only be called within an ImGui frame.
void showMessageOnMemoryError(void const* caller, std::function<void()> const& func);
