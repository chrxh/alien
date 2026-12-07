#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <Engine/Impl/Metal/MetalBudgetMath.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "MetalBudgetMathSource.h"

using namespace AlienMetal;

namespace
{
    struct BudgetInput
    {
        UInt64 first;
        UInt64 second;
        UInt floatInput;
        UInt padding;
    };

    struct BudgetOutput
    {
        UInt64 sum;
        UInt64 difference;
        UInt64 fromFloat;
        UInt toFloat;
        UInt padding;
    };

    static_assert(sizeof(BudgetInput) == 24);
    static_assert(sizeof(BudgetOutput) == 32);

    void require(bool condition, std::string const& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    std::vector<BudgetInput> makeInputs()
    {
        std::vector<BudgetInput> inputs;
        auto add = [&](UInt64 first, UInt64 second, UInt floatInput = 0)
        {
            inputs.push_back({first, second, floatInput, 0});
        };
        std::array<UInt64, 18> boundaries{
            0, 1, 2, 3, 0x000fffffffffffffull, 0x0010000000000000ull, 0x0010000000000001ull,
            0x3690000000000000ull, 0x36a0000000000000ull, 0x380fffffe0000000ull, 0x3810000000000000ull,
            0x3ff0000000000000ull, 0x3ff0000000000001ull, 0x3fffffffffffffffull,
            0x47efffffe0000000ull, 0x47effffff0000000ull, 0x7feffffffffffffeull, 0x7fefffffffffffffull};
        for (auto first : boundaries)
        {
            for (auto second : boundaries)
            {
                add(first, second);
            }
        }
        for (UInt exponent = 1; exponent < 2047; ++exponent)
        {
            auto base = UInt64(exponent) << 52;
            add(base, base - 1);
            add(base + 1, base);
            add(base - 1, base);
            if (exponent > 54)
            {
                auto halfUlp = UInt64(exponent - 53) << 52;
                for (UInt64 offset = 0; offset < 2; ++offset)
                {
                    add(base + offset, halfUlp - 1);
                    add(base + offset, halfUlp);
                    add(base + offset, halfUlp + 1);
                }
            }
        }
        for (UInt exponent = 0; exponent < 255; ++exponent)
        {
            for (UInt fraction : {0u, 1u, 2u, 0x003fffffu, 0x007ffffeu, 0x007fffffu})
            {
                auto bits = (exponent << 23) | fraction;
                auto value = std::bit_cast<UInt64>(double(std::bit_cast<float>(bits)));
                add(value, 0, bits);
                if (bits < 0x7f7fffffu)
                {
                    auto next = double(std::bit_cast<float>(bits + 1));
                    auto midpoint = (double(std::bit_cast<float>(bits)) + next) * 0.5;
                    auto midpointBits = std::bit_cast<UInt64>(midpoint);
                    add(midpointBits - 1, 0, bits);
                    add(midpointBits, 0, bits);
                    add(midpointBits + 1, 0, bits);
                }
            }
        }
        std::mt19937_64 random(42);
        for (int i = 0; i < 250000; ++i)
        {
            auto first = random() & 0x7fffffffffffffffull;
            auto second = random() & 0x7fffffffffffffffull;
            auto floatInput = UInt(random()) & 0x7fffffffu;
            if (first >= 0x7ff0000000000000ull)
            {
                first &= 0x7fefffffffffffffull;
            }
            if (second >= 0x7ff0000000000000ull)
            {
                second &= 0x7fefffffffffffffull;
            }
            if (floatInput >= 0x7f800000u)
            {
                floatInput &= 0x7f7fffffu;
            }
            add(first, second, floatInput);
            add(first, first == 0 ? 0 : first - 1, floatInput);
        }
        return inputs;
    }

    BudgetOutput nativeResult(BudgetInput const& input)
    {
        auto first = std::bit_cast<double>(input.first);
        auto second = std::bit_cast<double>(input.second);
        return {
            std::bit_cast<UInt64>(first + second),
            std::bit_cast<UInt64>(first > second ? first - second : 0.0),
            std::bit_cast<UInt64>(double(std::bit_cast<float>(input.floatInput))),
            std::bit_cast<UInt>(float(first)),
            0};
    }

    void compare(BudgetInput const& input, BudgetOutput const& actual, std::size_t index)
    {
        auto expected = nativeResult(input);
        if (actual.sum != expected.sum || actual.difference != expected.difference
            || actual.fromFloat != expected.fromFloat || actual.toFloat != expected.toFloat)
        {
            std::ostringstream message;
            message << "Budget arithmetic mismatch at case " << index << std::hex
                << ": inputs " << input.first << ' ' << input.second << ' ' << input.floatInput
                << ", sum " << actual.sum << '/' << expected.sum
                << ", difference " << actual.difference << '/' << expected.difference
                << ", fromFloat " << actual.fromFloat << '/' << expected.fromFloat
                << ", toFloat " << actual.toFloat << '/' << expected.toFloat;
            throw std::runtime_error(message.str());
        }
    }

    void checkHost(std::vector<BudgetInput> const& inputs)
    {
        for (std::size_t i = 0; i < inputs.size(); ++i)
        {
            auto const& input = inputs.at(i);
            compare(input, {budgetAdd(input.first, input.second), budgetSubtract(input.first, input.second),
                budgetFromFloatBits(input.floatInput), budgetToFloatBits(input.first), 0}, i);
        }
    }

    void checkGpu(std::vector<BudgetInput> const& inputs)
    {
        auto device = MTLCreateSystemDefaultDevice();
        require(device != nil, "No Metal device");
        auto options = [[MTLCompileOptions alloc] init];
        options.mathMode = MTLMathModeSafe;
        options.languageVersion = MTLLanguageVersion3_2;
        NSError* error = nil;
        auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:METAL_BUDGET_MATH_TEST_SOURCE] options:options error:&error];
        require(library != nil, error != nil ? error.localizedDescription.UTF8String : "No Metal library");
        auto function = [library newFunctionWithName:@"checkBudgetMath"];
        auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        require(pipeline != nil, error != nil ? error.localizedDescription.UTF8String : "No Metal pipeline");
        auto inputBuffer = [device newBufferWithBytes:inputs.data() length:inputs.size() * sizeof(BudgetInput) options:MTLResourceStorageModeShared];
        auto outputBuffer = [device newBufferWithLength:inputs.size() * sizeof(BudgetOutput) options:MTLResourceStorageModeShared];
        require(inputBuffer != nil && outputBuffer != nil, "Could not allocate budget buffers");
        auto queue = [device newCommandQueue];
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        require(queue != nil && command != nil && encoder != nil, "Could not create budget commands");
        UInt count = UInt(inputs.size());
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:inputBuffer offset:0 atIndex:0];
        [encoder setBuffer:outputBuffer offset:0 atIndex:1];
        [encoder setBytes:&count length:sizeof(count) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        require(command.status == MTLCommandBufferStatusCompleted,
            command.error != nil ? command.error.localizedDescription.UTF8String : "Budget GPU command failed");
        auto output = static_cast<BudgetOutput const*>(outputBuffer.contents);
        for (std::size_t i = 0; i < inputs.size(); ++i)
        {
            compare(inputs.at(i), output[i], i);
        }
    }
}

int main()
{
    @autoreleasepool
    {
        try
        {
            auto inputs = makeInputs();
            checkHost(inputs);
            std::cout << "[PASS] CPU positive binary64 arithmetic (" << inputs.size() << " cases)\n";
            checkGpu(inputs);
            std::cout << "[PASS] Metal positive binary64 arithmetic (" << inputs.size() << " cases)\n";
            return 0;
        }
        catch (std::exception const& error)
        {
            std::cerr << "[FAIL] " << error.what() << '\n';
            return 1;
        }
    }
}
