#pragma once

#include <chrono>
#include <filesystem>
#include <optional>
#include <vector>

#include <Base/Singleton.h>

#include <Video/CameraPath.h>
#include <Video/Definitions.h>
#include <Video/RecordingSchedule.h>

#include "Definitions.h"
#include "MainLoopEntity.h"
#include "PictureGuiService.h"

// Flies the camera along a path through waypoints and records the flight as a video. During the recording, the controller calculates the
// time steps of the simulation itself, so that each frame of the video shows the simulation as many time steps later as the time-lapse
// prescribes, independent of how fast the frames are rendered.
class RecorderController : public MainLoopEntity
{
    MAKE_SINGLETON(RecorderController);

public:
    static auto constexpr MaxDuration = 3600.0f;
    static auto constexpr MinTimeLapse = 0.01f;
    static auto constexpr MaxTimeLapse = 100000.0f;

    static auto constexpr DefaultSmoothing = 1.0f;
    static auto constexpr DefaultFps = 30;
    static auto constexpr DefaultResolutionPreset = 0;
    static auto constexpr DefaultBitRate = 30;
    static auto constexpr DefaultTimestepsPerSecond = 60;
    static auto constexpr DefaultTimeLapseAndZoomShown = true;
    static auto constexpr DefaultSimulationStartedWithFlight = true;

    std::vector<CameraWaypoint> const& getWaypoints() const;
    void setWaypoints(std::vector<CameraWaypoint> const& waypoints);

    // Standard deviation of the Gaussian kernel in seconds
    float getSmoothing() const;
    void setSmoothing(float value);

    int getFps() const;
    void setFps(int value);

    int getResolutionPreset() const;
    void setResolutionPreset(int value);

    // In MBit per second
    int getBitRate() const;
    void setBitRate(int value);

    // Speed of the simulation in the video at a time-lapse of 1
    int getTimestepsPerSecond() const;
    void setTimestepsPerSecond(int value);

    // The current time-lapse and zoom are shown in the lower right corner of the view and the video
    bool isTimeLapseAndZoomShown() const;
    void setTimeLapseAndZoomShown(bool value);

    // A paused simulation runs during the playback and the recording and is paused again afterwards
    bool isSimulationStartedWithFlight() const;
    void setSimulationStartedWithFlight(bool value);

    // A camera flight file contains the waypoints and the settings in JSON format
    bool saveFlight(std::filesystem::path const& filename) const;

    // The current waypoints and settings are kept if the file cannot be read
    bool loadFlight(std::filesystem::path const& filename);

    CameraWaypoint createWaypointFromView() const;
    void moveViewToWaypoint(CameraWaypoint const& waypoint) const;

    // Requires at least one waypoint
    CameraPath createPath() const;
    RecordingSchedule createRecordingSchedule() const;

    bool isPlaying() const;
    bool isRecording() const;

    // The playback shows the camera flight in real time while the simulation keeps its speed
    void startPlayback();

    // Renders at native pixel resolution or the selected video preset. Throws an AlienException if the video cannot be created.
    void startRecording(std::filesystem::path const& filename);

    // A stopped recording keeps the frames that have been recorded so far
    void stop();

    // Seconds of the camera flight shown in the current frame
    std::optional<float> getPlaybackTime() const;

    struct RecordingProgress
    {
        int frame = 0;
        int numFrames = 0;
        IntVector2D resolution;
        IntVector2D viewSize;
    };
    std::optional<RecordingProgress> getRecordingProgress() const;

    // Has to be called before the simulation is drawn, so that the frame shows the current camera
    void processCamera();

private:
    void init() override;
    void process() override {}
    void shutdown() override;

    void processPlayback();
    void finishPlayback();
    void processRecording();
    void calcTimestepsForRecording();
    void finishRecording(bool reportResult);

    void applyCameraState(CameraState const& state) const;
    void drawTimeLapseAndZoom(CameraState const& state) const;
    void drawTimeLapseAndZoom(PictureData& frame);

    std::vector<CameraWaypoint> _waypoints;
    float _smoothing = DefaultSmoothing;
    int _fps = DefaultFps;
    int _resolutionPreset = DefaultResolutionPreset;
    int _bitRate = DefaultBitRate;
    int _timestepsPerSecond = DefaultTimestepsPerSecond;
    bool _timeLapseAndZoomShown = DefaultTimeLapseAndZoomShown;
    bool _simulationStartedWithFlight = DefaultSimulationStartedWithFlight;

    struct Playback
    {
        std::chrono::steady_clock::time_point start;
        float time = 0;
        bool simulationStarted = false;
    };
    std::optional<Playback> _playback;

    struct Recording
    {
        RecordingSchedule schedule;
        VideoWriter videoWriter;
        std::filesystem::path filename;
        IntVector2D resolution;
        IntVector2D viewSize;

        int frame = 0;
        uint64_t pendingTimesteps = 0;
        bool captureRequested = false;
        uint64_t maxTimestepsPerFrame = 1;

        // The label with the time-lapse and the zoom is only rendered again when its text changes
        std::string labelText;
        std::optional<PictureGuiService::OverlayText> label;

        // Settings of the simulation that the recording overrides
        bool syncSimulationWithRendering = false;
        int syncSimulationWithRenderingRatio = 0;
        bool simulationStarted = false;
    };
    std::optional<Recording> _recording;
};
