#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

#include "MetalEditData.h"

namespace AlienMetal
{
    class MetalTopologyEditor
    {
    public:
        MetalTopologyEditor(std::span<Particle> particles, std::span<Connection> connections, std::span<ParticleProperties const> properties,
            std::span<UInt const> selection, Float2 worldSize, std::span<float const> maxBindingDistance)
            : _particles(particles), _connections(connections), _properties(properties), _selection(selection), _world(worldSize), _maxDistance(maxBindingDistance)
        {
            if (selection.size() != particles.size() || properties.size() != particles.size())
            {
                throw std::invalid_argument("Metal topology selection does not match the live world");
            }
            for (std::size_t i = 0; i < particles.size(); ++i)
            {
                auto const& p = particles[i];
                if (selection[i] > 2 || p.connectionCount > CONNECTION_LIMIT || p.connectionStart > connections.size()
                    || connections.size() - p.connectionStart < CONNECTION_LIMIT || properties[i].color >= maxBindingDistance.size())
                {
                    throw std::invalid_argument("Metal topology editing requires valid live connection slots");
                }
                for (UInt j = 0; j < p.connectionCount; ++j)
                {
                    if (connections[p.connectionStart + j].particleIndex >= particles.size())
                    {
                        throw std::invalid_argument("Metal topology editing encountered an invalid neighbor");
                    }
                }
            }
        }

        void apply(TopologyEdit const& edit)
        {
            if (edit.operation == TopologyOperation::Relax)
            {
                relax(edit.includeClusters);
                return;
            }
            std::vector<std::pair<UInt64, UInt>> grid;
            auto connects = edit.operation == TopologyOperation::Glue || edit.operation == TopologyOperation::GlueExternal
                || edit.operation == TopologyOperation::Reconnect;
            if (connects)
            {
                grid.reserve(_particles.size());
                for (UInt i = 0; i < _particles.size(); ++i)
                {
                    grid.emplace_back(key(int(_particles[i].position.x), int(_particles[i].position.y)), i);
                }
                std::ranges::sort(grid);
            }
            if (edit.operation == TopologyOperation::Cut || edit.operation == TopologyOperation::Tear || edit.operation == TopologyOperation::Reconnect)
            {
                for (UInt i = 0; i < _particles.size(); ++i)
                {
                    auto& object = _particles[i];
                    for (UInt slot = 0; slot < object.connectionCount;)
                    {
                        auto j = connection(i, slot).particleIndex;
                        bool remove = false;
                        if (edit.operation == TopologyOperation::Cut)
                        {
                            auto start = add(object.position, direction(subtract(edit.start, object.position)));
                            auto end = add(start, subtract(edit.end, edit.start));
                            auto other = add(object.position, direction(subtract(_particles[j].position, object.position)));
                            remove = (!edit.onlySelected || (selected(i, edit.includeClusters) && selected(j, edit.includeClusters)))
                                && crossing(object.position, other, start, end);
                        }
                        else if (_selection[i] == 1 && _selection[j] != 1)
                        {
                            remove = length(direction(subtract(_particles[j].position, object.position))) > _maxDistance[_properties[i].color];
                        }
                        if (remove)
                        {
                            erase(i, j);
                            erase(j, i);
                        }
                        else
                        {
                            ++slot;
                        }
                    }
                }
            }
            if (connects)
            {
                bool within = edit.operation == TopologyOperation::Glue;
                bool clusters = edit.operation == TopologyOperation::Reconnect ? false : edit.includeClusters;
                for (UInt i = 0; i < _particles.size(); ++i)
                {
                    if (!selected(i, clusters))
                    {
                        continue;
                    }
                    auto position = _particles[i].position;
                    for (int dy = -2; dy <= 2 && _particles[i].connectionCount < CONNECTION_LIMIT; ++dy)
                    {
                        for (int dx = -2; dx <= 2 && _particles[i].connectionCount < CONNECTION_LIMIT; ++dx)
                        {
                            auto cell = key(int(position.x) + dx, int(position.y) + dy);
                            auto first = std::lower_bound(grid.begin(), grid.end(), std::pair<UInt64, UInt>{cell, 0});
                            for (; first != grid.end() && first->first == cell && _particles[i].connectionCount < CONNECTION_LIMIT; ++first)
                            {
                                auto j = first->second;
                                if (i == j || selected(j, clusters) != within || (within && j < i) || _particles[j].connectionCount == CONNECTION_LIMIT
                                    || ((_particles[i].flags ^ _particles[j].flags) & DETACHED_PARTICLE) != 0
                                    || length(subtract(_particles[j].position, position)) > 1.3f || connected(i, j))
                                {
                                    continue;
                                }
                                auto saved = _particles[i];
                                std::array<Connection, CONNECTION_LIMIT> original;
                                std::copy_n(_connections.begin() + saved.connectionStart, CONNECTION_LIMIT, original.begin());
                                if (insert(i, j) && !insert(j, i))
                                {
                                    _particles[i] = saved;
                                    std::copy(original.begin(), original.end(), _connections.begin() + saved.connectionStart);
                                }
                            }
                        }
                    }
                }
            }
        }

    private:
        static Float2 add(Float2 a, Float2 b)
        {
            return {a.x + b.x, a.y + b.y};
        }
        static Float2 subtract(Float2 a, Float2 b)
        {
            return {a.x - b.x, a.y - b.y};
        }
        static float length(Float2 a)
        {
            return std::hypot(a.x, a.y);
        }
        Float2 direction(Float2 a) const
        {
            return {a.x - _world.x * std::nearbyint(a.x / _world.x), a.y - _world.y * std::nearbyint(a.y / _world.y)};
        }
        static float angle(Float2 a)
        {
            if (length(a) < 1.0e-4f)
            {
                return 0;
            }
            auto value = std::atan2(a.x, -a.y) * (180.0f / 3.14159265358979f);
            return value < 0 ? value + 360.0f : value;
        }
        static float difference(float a, float b)
        {
            auto value = a - b;
            return value < 0 ? value + 360.0f : value > 360 ? value - 360.0f : value;
        }
        bool selected(UInt i, bool clusters) const
        {
            return clusters ? _selection[i] != 0 : _selection[i] == 1;
        }
        Connection& connection(UInt i, UInt slot)
        {
            return _connections[_particles[i].connectionStart + slot];
        }
        bool connected(UInt i, UInt j)
        {
            for (UInt slot = 0; slot < _particles[i].connectionCount; ++slot)
            {
                if (connection(i, slot).particleIndex == j)
                {
                    return true;
                }
            }
            return false;
        }
        void erase(UInt i, UInt j)
        {
            auto& p = _particles[i];
            for (UInt slot = 0; slot < p.connectionCount; ++slot)
            {
                if (connection(i, slot).particleIndex != j)
                {
                    continue;
                }
                auto sector = connection(i, slot).angleFromPrevious;
                for (UInt next = slot + 1; next < p.connectionCount; ++next)
                {
                    connection(i, next - 1) = connection(i, next);
                }
                --p.connectionCount;
                if (p.connectionCount != 0)
                {
                    connection(i, slot % p.connectionCount).angleFromPrevious += sector;
                }
                connection(i, p.connectionCount) = {};
                return;
            }
        }
        bool insert(UInt i, UInt j)
        {
            auto& p = _particles[i];
            auto displacement = direction(subtract(_particles[j].position, p.position));
            auto newAngle = angle(displacement);
            Connection added{j, length(displacement), 360};
            if (p.connectionCount == 0)
            {
                connection(i, p.connectionCount++) = added;
                return true;
            }
            auto neighborAngle = [&](UInt slot) { return angle(direction(subtract(_particles[connection(i, slot).particleIndex].position, p.position))); };
            if (p.connectionCount == 1)
            {
                auto sector = difference(newAngle, neighborAngle(0));
                if (sector < 1.0e-5f || 360 - sector < 1.0e-5f)
                {
                    return false;
                }
                connection(i, 0).angleFromPrevious = 360 - sector;
                added.angleFromPrevious = sector;
                connection(i, p.connectionCount++) = added;
                return true;
            }
            for (UInt slot = 0; slot < p.connectionCount; ++slot)
            {
                auto previous = neighborAngle((slot + p.connectionCount - 1) % p.connectionCount);
                auto next = neighborAngle(slot);
                auto total = difference(next, previous);
                auto part = difference(newAngle, previous);
                if (part > total)
                {
                    continue;
                }
                auto reference = connection(i, slot).angleFromPrevious;
                added.angleFromPrevious = std::min(reference, reference * (total != 0 ? part / total : 0.5f));
                if (added.angleFromPrevious < 1.0e-5f)
                {
                    return false;
                }
                auto insertion = slot == 0 ? p.connectionCount : slot;
                for (UInt k = p.connectionCount; k > insertion; --k)
                {
                    connection(i, k) = connection(i, k - 1);
                }
                connection(i, insertion) = added;
                connection(i, (insertion + 1) % (p.connectionCount + 1)).angleFromPrevious = reference - added.angleFromPrevious;
                ++p.connectionCount;
                return true;
            }
            return false;
        }
        void relax(bool clusters)
        {
            for (UInt i = 0; i < _particles.size(); ++i)
            {
                if (!selected(i, clusters))
                {
                    continue;
                }
                auto const& p = _particles[i];
                for (UInt slot = 0; slot < p.connectionCount; ++slot)
                {
                    auto j = connection(i, slot).particleIndex;
                    if (selected(j, clusters))
                    {
                        connection(i, slot).distance = length(direction(subtract(_particles[j].position, p.position)));
                    }
                }
                for (UInt slot = 0; p.connectionCount > 1 && slot < p.connectionCount; ++slot)
                {
                    auto before = connection(i, (slot + p.connectionCount - 1) % p.connectionCount).particleIndex;
                    auto j = connection(i, slot).particleIndex;
                    if (selected(before, clusters) && selected(j, clusters))
                    {
                        auto actual = difference(angle(direction(subtract(_particles[j].position, p.position))),
                            angle(direction(subtract(_particles[before].position, p.position))));
                        auto delta = actual - connection(i, slot).angleFromPrevious;
                        auto& next = connection(i, (slot + 1) % p.connectionCount).angleFromPrevious;
                        if (next - delta >= 0)
                        {
                            connection(i, slot).angleFromPrevious = actual;
                            next -= delta;
                        }
                    }
                }
            }
        }
        UInt64 key(int x, int y) const
        {
            auto width = int(_world.x);
            auto height = int(_world.y);
            x = (x % width + width) % width;
            y = (y % height + height) % height;
            return UInt64(UInt(y)) * UInt(width) + UInt(x);
        }
        static bool crossing(Float2 a, Float2 b, Float2 c, Float2 d)
        {
            auto u = subtract(b, a);
            auto v = subtract(d, c);
            auto divisor = v.x * u.y - v.y * u.x;
            if (std::abs(divisor) < 1.0e-5f)
            {
                return false;
            }
            auto m = (u.x * (c.y - a.y) - u.y * (c.x - a.x)) / divisor;
            auto t = std::abs(u.x) > 1.0e-5f ? (c.x - a.x + m * v.x) / u.x
                : std::abs(u.y) > 1.0e-5f ? (c.y - a.y + m * v.y) / u.y : -1.0f;
            return m >= -1.0e-5f && m <= 1.0f + 1.0e-5f && t >= -1.0e-5f && t <= 1.0f + 1.0e-5f;
        }

        std::span<Particle> _particles;
        std::span<Connection> _connections;
        std::span<ParticleProperties const> _properties;
        std::span<UInt const> _selection;
        Float2 _world;
        std::span<float const> _maxDistance;
    };
}
