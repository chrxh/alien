#pragma once

#include <chrono>
#include <deque>
#include <optional>

#include <Base/Singleton.h>

#include <Data/Descs.h>
#include <Data/SimulationParameters.h>
#include <Persister/Interface/ContentSnapshot.h>

class TemporalControlService
{
    MAKE_SINGLETON(TemporalControlService);

public:
    static auto constexpr MaxNumPreviousTimesteps = 20;
    static constexpr std::uint64_t MAX_UNDO_DISK_BYTES = 2ull * 1024 * 1024 * 1024;

    void calcSingleTimestep();
    bool hasPreviousTimestep();
    void restorePreviousTimestep();
    int getNumPreviousTimesteps();
    void clearPreviousTimesteps();

    void createFlashback();
    void createFlashback(ContentDesc const& simulationData);
    void clearSnapshots();
    bool hasFlashback() const;
    void restoreFlashback();

private:
    struct Snapshot
    {
        uint64_t timestep = 0;
        std::chrono::milliseconds realTime;
        SimulationParameters parameters;
        std::unique_ptr<ContentSnapshot> data;
    };
    Snapshot createSnapshot() const;
    Snapshot createSnapshot(ContentDesc const& simulationData) const;
    void applySnapshot(Snapshot const& snapshot) const;
    void restorePosition(RealVector2D& position, RealVector2D const& velocity, RealVector2D const& origPosition, RealVector2D const& origVelocity) const;

    void clearPreviousTimestepsOfOtherSessions();

    std::optional<Snapshot> _flashback;
    std::deque<Snapshot> _previousTimesteps;
    std::optional<int> _sessionId;
};
