#pragma once

#include <Base/Singleton.h>

#include <Data/CellTypeConstants.h>
#include <Data/GenomeDesc.h>

#include "AlienDialog.h"

class CreateSpawningPointDialog : public AlienDialog
{
    MAKE_SINGLETON_NO_DEFAULT_CONSTRUCTION(CreateSpawningPointDialog);

public:
    void open(GenomeDesc const& genome);

private:
    CreateSpawningPointDialog();

    void processIntern() override;

    void onCreateSpawningPoint();

    GenomeDesc _genome;
    int _mode = SpawningPointMode_FixedGenome;
    int _interval = Const::SpawningPointInterval_Default;
    int _maxNumGenomes = Const::SpawningPointMaxNumGenomes_Default;
    int _restrictToColors = Const::RestrictToColors_Default;
};
