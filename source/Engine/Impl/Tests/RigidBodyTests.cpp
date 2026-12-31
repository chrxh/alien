#include <cmath>
#include <ranges>

#include <gtest/gtest.h>

#include <Base/Math.h>
#include <Base/NumberGenerator.h>

#include <Data/DescEditService.h>
#include <Data/Descs.h>

#include <Engine/Interface/ShallowUpdateSelectionData.h>
#include <Engine/Interface/SimulationFacade.h>

#include "IntegrationTestFramework.h"

class RigidBodyTests : public IntegrationTestFramework
{
public:
    RigidBodyTests()
        : IntegrationTestFramework()
    {
        _parameters.friction.baseValue = 0;
        _simulationFacade->setSimulationParameters(_parameters);
    }

    ~RigidBodyTests() = default;

protected:
    ContentDesc createRectangle(RealVector2D const& center, IntVector2D const& size, ObjectTypeDesc const& type = RigidSolidDesc()) const
    {
        ContentDesc result;
        for (int x = 0; x < size.x; ++x) {
            for (int y = 0; y < size.y; ++y) {
                auto relPos = RealVector2D{toFloat(x) - toFloat(size.x - 1) / 2, toFloat(y) - toFloat(size.y - 1) / 2};
                result._objects.emplace_back(ObjectDesc().pos(center + relPos).type(type));
            }
        }
        DescEditService::get().reconnectObjects(result, 1.1f);
        return result;
    }

    std::vector<ObjectDesc> getObjects(ContentDesc const& data, ContentDesc const& body) const
    {
        auto cache = data.createCache();
        std::vector<ObjectDesc> result;
        for (auto const& object : body._objects) {
            result.emplace_back(data.getObjectRef(object._id, cache));
        }
        return result;
    }

    RealVector2D calcCenter(std::vector<ObjectDesc> const& objects) const
    {
        RealVector2D result;
        for (auto const& object : objects) {
            result += object._pos / toFloat(objects.size());
        }
        return result;
    }

    RealVector2D calcVelocity(std::vector<ObjectDesc> const& objects) const
    {
        RealVector2D result;
        for (auto const& object : objects) {
            result += object._vel / toFloat(objects.size());
        }
        return result;
    }

    // In degrees per timestep
    float calcAngularVelocity(std::vector<ObjectDesc> const& objects) const
    {
        auto center = calcCenter(objects);
        auto velocity = calcVelocity(objects);
        auto angularMomentum = 0.0f;
        auto inertia = 0.0f;
        for (auto const& object : objects) {
            auto relPos = object._pos - center;
            auto relVel = object._vel - velocity;
            angularMomentum += relPos.x * relVel.y - relPos.y * relVel.x;
            inertia += relPos.x * relPos.x + relPos.y * relPos.y;
        }
        return angularMomentum / inertia * Const::RadToDeg;
    }

    void expectSameShape(ContentDesc const& expected, std::vector<ObjectDesc> const& actual) const
    {
        for (auto const& reference : {0, toInt(actual.size()) / 2}) {
            for (int i = 0; i < toInt(actual.size()); ++i) {
                auto expectedDistance = Math::length(expected._objects.at(i)._pos - expected._objects.at(reference)._pos);
                auto actualDistance = Math::length(actual.at(i)._pos - actual.at(reference)._pos);
                EXPECT_NEAR(expectedDistance, actualDistance, 0.01f);
            }
        }
    }
};

TEST_F(RigidBodyTests, bodyMovesAndRotatesWithoutDeformation)
{
    _parameters.maxBindingDistance.value = ColorVector<float>::uniform(0.5f);
    _simulationFacade->setSimulationParameters(_parameters);

    auto body = createRectangle({500.0f, 500.0f}, {20, 6});
    DescEditService::get().accelerate(body, {0.1f, -0.05f}, 0.5f);

    _simulationFacade->setSimulationData(body);
    _simulationFacade->calcTimesteps(1000);

    auto objects = getObjects(_simulationFacade->getSimulationData(), body);
    expectSameShape(body, objects);
    EXPECT_TRUE(approxCompare(RealVector2D{600.0f, 450.0f}, calcCenter(objects), 0.1f));
    EXPECT_NEAR(0.5f, calcAngularVelocity(objects), 0.005f);
}

TEST_F(RigidBodyTests, differentVelocitiesOfObjectsAreCombined)
{
    auto body = createRectangle({500.0f, 500.0f}, {10, 10});
    for (auto& object : body._objects) {
        object._vel = {NumberGenerator::get().getRandomFloat(-0.5f, 0.5f), NumberGenerator::get().getRandomFloat(-0.5f, 0.5f)};
    }
    auto origVelocity = calcVelocity(body._objects);
    auto origAngularVelocity = calcAngularVelocity(body._objects);

    _simulationFacade->setSimulationData(body);
    _simulationFacade->calcTimesteps(100);

    auto objects = getObjects(_simulationFacade->getSimulationData(), body);
    expectSameShape(body, objects);
    EXPECT_TRUE(approxCompare(origVelocity, calcVelocity(objects), 0.001f));
    EXPECT_NEAR(origAngularVelocity, calcAngularVelocity(objects), 0.05f);
}

TEST_F(RigidBodyTests, bodyIsKeptAcrossWorldBorder)
{
    auto body = createRectangle({990.0f, 500.0f}, {10, 6});
    DescEditService::get().accelerate(body, {0.2f, 0}, 0);

    _simulationFacade->setSimulationData(body);
    _simulationFacade->calcTimesteps(150);

    auto objects = getObjects(_simulationFacade->getSimulationData(), body);
    expectSameShape(body, objects);
    EXPECT_NEAR(20.0f, calcCenter(objects).x, 0.1f);
}

TEST_F(RigidBodyTests, bodyLargerThanHalfWorldIsKept)
{
    auto body = createRectangle({500.0f, 500.0f}, {700, 3});
    DescEditService::get().accelerate(body, {0.1f, 0}, 0.01f);

    _simulationFacade->setSimulationData(body);
    _simulationFacade->calcTimesteps(300);

    auto objects = getObjects(_simulationFacade->getSimulationData(), body);
    expectSameShape(body, objects);
    EXPECT_TRUE(approxCompare(RealVector2D{530.0f, 500.0f}, calcCenter(objects), 0.1f));
}

TEST_F(RigidBodyTests, staticBodyAsLargeAsWorldIsKept)
{
    for (auto const& velocity : {0.0f, 0.1f}) {
        auto floor = createRectangle({500.0f, 500.0f}, {1000, 3});
        for (auto& object : floor._objects) {
            object._isStatic = true;
            object._vel = {velocity, 0};
        }

        _simulationFacade->setSimulationData(floor);
        _simulationFacade->calcTimesteps(100);

        auto objects = getObjects(_simulationFacade->getSimulationData(), floor);
        for (auto const& [origObject, object] : std::views::zip(floor._objects, objects)) {
            auto expectedPos = RealVector2D{std::fmod(origObject._pos.x + velocity * 100, 1000.0f), origObject._pos.y};
            EXPECT_TRUE(approxCompare(expectedPos, object._pos, 0.01f));
        }
    }
}

TEST_F(RigidBodyTests, collisionConservesMomentumWithoutPenetration)
{
    auto body = createRectangle({480.0f, 500.0f}, {10, 20});
    auto otherBody = createRectangle({520.0f, 503.0f}, {10, 10});
    DescEditService::get().accelerate(body, {0.3f, 0}, 0);
    auto data = ContentDesc().add(ContentDesc(body), false).add(ContentDesc(otherBody), false);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(400);

    auto actualData = _simulationFacade->getSimulationData();
    auto objects = getObjects(actualData, body);
    auto otherObjects = getObjects(actualData, otherBody);
    expectSameShape(body, objects);
    expectSameShape(otherBody, otherObjects);

    auto velocity = calcVelocity(objects);
    auto otherVelocity = calcVelocity(otherObjects);
    EXPECT_GT(otherVelocity.x, 0.1f);
    EXPECT_LT(velocity.x, 0.25f);
    EXPECT_NEAR(200 * 0.3f, 200 * velocity.x + 100 * otherVelocity.x, 1.0f);

    for (auto const& object : objects) {
        for (auto const& otherObject : otherObjects) {
            EXPECT_GT(Math::length(object._pos - otherObject._pos), 0.6f);
        }
    }
}

TEST_F(RigidBodyTests, softObjectsPushBodyWithoutPenetration)
{
    for (auto const& type : std::vector<ObjectTypeDesc>{ElasticSolidDesc(), FreeCellDesc()}) {
        for (auto const& isStatic : {false, true}) {
            auto body = createRectangle({500.0f, 520.0f}, {40, 4});
            for (auto& object : body._objects) {
                object._isStatic = isStatic;
            }
            auto softBody = createRectangle({500.0f, 500.0f}, {10, 10}, type);
            DescEditService::get().accelerate(softBody, {0, 0.8f}, 0);
            auto data = ContentDesc().add(ContentDesc(body), false).add(ContentDesc(softBody), false);

            _simulationFacade->setSimulationData(data);
            _simulationFacade->calcTimesteps(100);

            auto actualData = _simulationFacade->getSimulationData();
            auto objects = getObjects(actualData, body);
            auto softObjects = getObjects(actualData, softBody);
            expectSameShape(body, objects);
            auto surfaceStart = objects.front()._pos;
            auto surfaceDirection = objects.at(39 * 4)._pos - surfaceStart;
            for (auto const& softObject : softObjects) {
                auto relPos = softObject._pos - surfaceStart;
                EXPECT_LT(surfaceDirection.x * relPos.y - surfaceDirection.y * relPos.x, 0.0f);
            }
            auto mass = std::holds_alternative<ElasticSolidDesc>(type) ? 100.0f : 50.0f;
            EXPECT_EQ(isStatic, calcVelocity(objects).y == 0);
            if (!isStatic) {
                EXPECT_NEAR(mass * 0.8f, mass * calcVelocity(softObjects).y + 160.0f * calcVelocity(objects).y, mass * 0.8f * 0.1f);
            }
        }
    }
}

TEST_F(RigidBodyTests, softObjectsStayInsideRing)
{
    for (auto const& numObjects : {16, 40}) {
        auto radius = toFloat(numObjects) / 6.283f;
        ContentDesc ring;
        for (int i = 0; i < numObjects; ++i) {
            auto relPos = Math::unitVectorOfAngle(360.0f * toFloat(i) / toFloat(numObjects)) * radius;
            ring._objects.emplace_back(ObjectDesc().pos(RealVector2D{500.0f, 500.0f} + relPos).type(RigidSolidDesc()));
        }
        DescEditService::get().reconnectObjects(ring, 1.1f);
        ContentDesc softObject;
        softObject._objects.emplace_back(ObjectDesc().pos({500.0f, 500.0f}).vel({0.3f, 0.1f}).type(FreeCellDesc()));
        auto data = ContentDesc().add(ContentDesc(ring), false).add(ContentDesc(softObject), false);

        _simulationFacade->setSimulationData(data);
        _simulationFacade->calcTimesteps(300);

        auto actualData = _simulationFacade->getSimulationData();
        auto actualSoftObject = getObjects(actualData, softObject).front();
        EXPECT_LT(Math::length(actualSoftObject._pos - calcCenter(getObjects(actualData, ring))), radius - 0.5f);
    }
}

TEST_F(RigidBodyTests, softObjectsBetweenBodiesTransferForces)
{
    auto floor = createRectangle({500.0f, 510.0f}, {40, 3});
    for (auto& object : floor._objects) {
        object._isStatic = true;
    }
    auto softBody = createRectangle({500.0f, 508.0f}, {20, 1}, FreeCellDesc());
    auto body = createRectangle({500.0f, 501.0f}, {20, 10});
    DescEditService::get().accelerate(body, {0, 0.2f}, 0);
    auto data = ContentDesc().add(ContentDesc(floor), false).add(ContentDesc(softBody), false).add(ContentDesc(body), false);

    _simulationFacade->setSimulationData(data);
    for (int i = 0; i < 40; ++i) {
        _simulationFacade->calcTimesteps(1);
        auto objects = getObjects(_simulationFacade->getSimulationData(), body);
        EXPECT_LT(calcCenter(objects).y + 4.5f, 509.0f - 2 * 0.8f + 0.4f);
    }
}

TEST_F(RigidBodyTests, softObjectsDoNotWeakenContactsBetweenBodies)
{
    auto floor = createRectangle({500.0f, 510.0f}, {60, 3});
    for (auto& object : floor._objects) {
        object._isStatic = true;
    }
    auto body = createRectangle({500.0f, 505.0f}, {41, 3});
    auto foot = createRectangle({500.0f, 507.5f}, {1, 2});
    body.add(ContentDesc(foot), false);
    DescEditService::get().reconnectObjects(body, 1.1f);
    auto softBody = createRectangle({500.0f, 502.0f}, {41, 3}, FreeCellDesc());
    DescEditService::get().accelerate(softBody, {0, 0.8f}, 0);
    auto data = ContentDesc().add(ContentDesc(floor), false).add(ContentDesc(softBody), false).add(ContentDesc(body), false);

    _simulationFacade->setSimulationData(data);
    for (int i = 0; i < 20; ++i) {
        _simulationFacade->calcTimesteps(1);
        auto actualFoot = getObjects(_simulationFacade->getSimulationData(), foot);
        EXPECT_LT(actualFoot.back()._pos.y, 509.0f - 0.8f + 0.3f);
    }
}

TEST_F(RigidBodyTests, stickyObjectsAreNotConnectedToStaticBody)
{
    auto wall = createRectangle({500.0f, 505.0f}, {40, 3});
    for (auto& object : wall._objects) {
        object._isStatic = true;
    }
    auto softBody = createRectangle({500.0f, 500.0f}, {5, 5}, FreeCellDesc());
    for (auto& object : softBody._objects) {
        object._sticky = true;
    }
    DescEditService::get().accelerate(softBody, {0, 0.5f}, 0);
    auto data = ContentDesc().add(ContentDesc(wall), false).add(ContentDesc(softBody), false);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(50);

    for (auto const& [origObject, object] : std::views::zip(wall._objects, getObjects(_simulationFacade->getSimulationData(), wall))) {
        EXPECT_EQ(origObject._connections.size(), object._connections.size());
    }
}

TEST_F(RigidBodyTests, drivenBodyCarriesSoftObjects)
{
    for (auto const& type : std::vector<ObjectTypeDesc>{ElasticSolidDesc(), FreeCellDesc()}) {
        auto body = createRectangle({500.0f, 508.0f}, {100, 4});
        for (auto& object : body._objects) {
            object._isStatic = true;
        }
        DescEditService::get().accelerate(body, {0.2f, 0}, 0);
        auto softBody = createRectangle({500.0f, 500.0f}, {10, 10}, type);
        DescEditService::get().accelerate(softBody, {0, 0.2f}, 0);
        auto data = ContentDesc().add(ContentDesc(body), false).add(ContentDesc(softBody), false);

        _simulationFacade->setSimulationData(data);
        _simulationFacade->calcTimesteps(50);

        EXPECT_GT(calcVelocity(getObjects(_simulationFacade->getSimulationData(), softBody)).x, 0.05f);
    }
}

TEST_F(RigidBodyTests, bodyRotatesAroundSingleStaticObject)
{
    for (auto const& projectileType : std::vector<ObjectTypeDesc>{RigidSolidDesc(), ElasticSolidDesc(), FreeCellDesc()}) {
        auto wheel = createRectangle({500.0f, 500.0f}, {21, 5});
        auto& axle = wheel._objects.at(10 * 5 + 2);
        axle._isStatic = true;
        auto projectile = createRectangle({508.0f, 480.0f}, {4, 4}, projectileType);
        DescEditService::get().accelerate(projectile, {0, 0.3f}, 0);
        auto data = ContentDesc().add(ContentDesc(wheel), false).add(ContentDesc(projectile), false);

        _simulationFacade->setSimulationData(data);
        _simulationFacade->calcTimesteps(200);

        auto objects = getObjects(_simulationFacade->getSimulationData(), wheel);
        expectSameShape(wheel, objects);
        EXPECT_TRUE(approxCompare(axle._pos, objects.at(10 * 5 + 2)._pos, 0.001f));
        EXPECT_GT(calcAngularVelocity(objects), 0.05f);
    }
}

TEST_F(RigidBodyTests, longBodyOnAxleIsStoppedByStaticSolid)
{
    auto bar = createRectangle({500.0f, 500.0f}, {601, 1});
    bar._objects.at(300)._isStatic = true;
    DescEditService::get().accelerate(bar, {0, 0}, 0.05f);
    auto obstacle = createRectangle({790.0f, 502.0f}, {10, 3}, ElasticSolidDesc());
    for (auto& object : obstacle._objects) {
        object._isStatic = true;
    }
    auto data = ContentDesc().add(ContentDesc(bar), false).add(ContentDesc(obstacle), false);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto objects = getObjects(_simulationFacade->getSimulationData(), bar);
    expectSameShape(bar, objects);
    EXPECT_NEAR(500.2f, objects.at(590)._pos.y, 0.1f);
    EXPECT_NEAR(0.0f, calcAngularVelocity(objects), 0.001f);
}

TEST_F(RigidBodyTests, staticBodyKeepsAngularVelocityAndDrivesOtherBody)
{
    auto motor = createRectangle({500.0f, 500.0f}, {31, 3});
    for (auto& object : motor._objects) {
        object._isStatic = true;
    }
    DescEditService::get().accelerate(motor, {0, 0}, 0.3f);
    auto body = createRectangle({512.0f, 507.0f}, {5, 5});
    auto data = ContentDesc().add(ContentDesc(motor), false).add(ContentDesc(body), false);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(1200);

    auto actualData = _simulationFacade->getSimulationData();
    auto motorObjects = getObjects(actualData, motor);
    expectSameShape(motor, motorObjects);
    EXPECT_TRUE(approxCompare(RealVector2D{500.0f, 500.0f}, calcCenter(motorObjects), 0.01f));
    EXPECT_NEAR(0.3f, calcAngularVelocity(motorObjects), 0.001f);
    EXPECT_GT(Math::length(calcVelocity(getObjects(actualData, body))), 0.02f);
}

TEST_F(RigidBodyTests, bodyIsStoppedByStaticObjects)
{
    for (auto const& type : std::vector<ObjectTypeDesc>{ElasticSolidDesc(), FreeCellDesc()}) {
        auto wall = createRectangle({520.0f, 500.0f}, {3, 40}, type);
        for (auto& object : wall._objects) {
            object._isStatic = true;
        }
        auto body = createRectangle({500.0f, 500.0f}, {10, 10});
        DescEditService::get().accelerate(body, {0.3f, 0}, 0);
        auto data = ContentDesc().add(ContentDesc(wall), false).add(ContentDesc(body), false);

        _simulationFacade->setSimulationData(data);
        _simulationFacade->calcTimesteps(500);

        auto objects = getObjects(_simulationFacade->getSimulationData(), body);
        expectSameShape(body, objects);
        EXPECT_LT(std::abs(calcVelocity(objects).x), 0.01f);
        EXPECT_NEAR(519.0f - 0.8f - 4.5f, calcCenter(objects).x, 0.2f);
    }
}

TEST_F(RigidBodyTests, cutBodySplits)
{
    auto body = createRectangle({500.0f, 500.0f}, {20, 4});
    _simulationFacade->setSimulationData(body);
    _simulationFacade->calcTimesteps(10);

    _simulationFacade->cutConnections({500.0f, 490.0f}, {500.0f, 510.0f}, false, false);
    _simulationFacade->setSelection({480.0f, 490.0f}, {500.0f, 510.0f});
    ShallowUpdateSelectionData updateData;
    updateData.considerClusters = false;
    updateData.velocity = RealVector2D{-0.1f, 0};
    _simulationFacade->shallowUpdateSelectedObjects(updateData);
    _simulationFacade->calcTimesteps(100);

    std::vector<ObjectDesc> leftObjects;
    std::vector<ObjectDesc> rightObjects;
    auto objects = getObjects(_simulationFacade->getSimulationData(), body);
    for (auto const& [origObject, object] : std::views::zip(body._objects, objects)) {
        (origObject._pos.x < 500.0f ? leftObjects : rightObjects).emplace_back(object);
    }
    EXPECT_NEAR(-0.1f, calcVelocity(leftObjects).x, 0.001f);
    EXPECT_NEAR(0.0f, calcVelocity(rightObjects).x, 0.001f);
}
