#pragma once

#include <vector>

// Interpolates keyframes linearly and smooths the result with a Gaussian kernel. Before the first and after the last keyframe, the linear
// interpolation continues point-symmetrically to them, so that the smoothed curve still starts and ends exactly at these keyframes. The
// periodic continuation repeats the keyframes instead, each repetition shifted by the change from the first to the last keyframe.
class SmoothCurve
{
public:
    struct Keyframe
    {
        double time = 0;
        std::vector<double> values;
    };

    enum class Continuation
    {
        PointSymmetric,
        Periodic
    };

    // The keyframes need strictly increasing times and equally many values. The smoothing is the standard deviation of the kernel in units of
    // time, zero leaves the linear interpolation as it is.
    SmoothCurve(std::vector<Keyframe> keyframes, double smoothing, Continuation continuation = Continuation::PointSymmetric);

    double getStartTime() const;
    double getEndTime() const;

    std::vector<double> getValues(double time) const;

private:
    // Includes the continuation beyond the first and the last keyframe
    double getLinearValue(int channel, double time) const;
    double getLinearValueWithinKeyframes(int channel, double time) const;

    std::vector<Keyframe> _keyframes;
    double _smoothing = 0;
    Continuation _continuation = Continuation::PointSymmetric;

    // Keyframes where the slope of the linear interpolation changes, i.e. the interior ones and, under the periodic continuation, the first
    // one. Their mirror images under the point-symmetric continuation are derived from them.
    struct Kink
    {
        double time = 0;
        std::vector<double> slopeChanges;
    };
    std::vector<Kink> _kinks;
};
