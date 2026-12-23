#pragma once

#include <string>

#include <Data/Colors.h>
#include <Data/SimulationParametersTypes.h>

#include "Definitions.h"
#include "ModalWindow.h"

class DigestionRulesDialog
{
public:
    DigestionRulesDialog();

    void open(std::string const& title, ColorVector<FloatColorRGB> const& customizationColors, DigestionRules const& rules);
    void process(DigestionRules& value);

private:
    void processContent(DigestionRules& value);
    void processRulesTable();
    bool processRule(DigestionRule& rule);
    void processSecondReactantColor(DigestionRule& rule);
    void processAddRuleButton();

    ModalWindow _modalWindow;
    ColorVector<FloatColorRGB> _customizationColors;
    DigestionRules _rules;
};
