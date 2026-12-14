# Unit tests in C++, by hand (no framework)

## The problem
Right now we test by editing `main.cpp`, printing a value, and checking it by eye. That breaks down quickly:
- you forget to re-check old cases after changing code (this is how bugs come back)
- printing and comparing by eye doesn't scale to hundreds of checks
- `main.cpp` should be the real program, not a scratch pad

A **unit test** is a small separate program that calls your functions with known inputs and **checks the
answers automatically**. It prints what failed, and its exit code tells the build system pass (0) or fail (non-zero).
Run it after every change and you know immediately if you broke something.

## The idea in 4 pieces
1. A **check** that compares a result to the expected value and reports failures.
2. **Test functions**, one per topic (`test_bf16_to_f32`, `test_f32_to_bf16`, …).
3. A **`main`** that runs them all and returns 0 if everything passed, 1 if anything failed.
4. **CMake/CTest** builds it as a separate executable and runs it with one command.

## 1. The check: a macro
```cpp
#include <cstdio>

static int g_failures = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            g_failures++;                                              \
        }                                                              \
    } while (0)
```
Why a **macro** and not a function? A macro is pasted into the code where you use it, so it can use:
- `__FILE__` / `__LINE__`: the file and line of the **check that failed** (a function would always report its own line)
- `#cond`: turns the expression into text, so the failure message shows exactly what you wrote

`do { ... } while (0)` is a standard trick that makes the macro behave like one statement
(so `if (x) CHECK(a); else ...` works). Just copy it.

Example failure output:
```
FAIL tests/test_tensor.cpp:12: f32_to_bf16(1.0f).bits == 0x3F81
```

## 2. Test functions
```cpp
#include "tensor.h"

static void test_bf16_to_f32() {
    CHECK(bf16_to_f32({0x3F80}) == 1.0f);
    CHECK(bf16_to_f32({0xC000}) == -2.0f);
}
```
Comparing floats with `==` is fine **here** because these values are exact. For results of math
(like softmax later) you need a tolerance: `std::fabs(a - b) < 1e-4f`, which gives a second macro, `CHECK_NEAR`.

## 3. main
```cpp
int main() {
    test_bf16_to_f32();
    test_f32_to_bf16();
    if (g_failures == 0) { std::printf("all tests passed\n"); return 0; }
    std::printf("%d check(s) failed\n", g_failures);
    return 1;
}
```
The **return value** matters: 0 means success to the shell and to CTest, non-zero means failure.

## 4. CMake + CTest
The test program needs `tensor.cpp` but must **not** include `main.cpp` (two `main` functions → link error).
So put the engine code in a **library** that both programs link:
```cmake
add_library(engine src/tensor.cpp)
target_include_directories(engine PUBLIC src)

add_executable(${PROJECT_NAME} src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE engine)

enable_testing()
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE engine)
add_test(NAME tensor COMMAND test_tensor)
```
This replaces the `file(GLOB_RECURSE ...)` line. Each new `.cpp` file is added to `add_library(engine ...)` by hand.

Run:
```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure    # runs every registered test
./build/test_tensor                           # or run one test program directly
```

## Habit: see a test fail first
After writing a test, break the code on purpose (e.g. remove the rounding line) and confirm the test **fails**.
A test that can never fail is useless.
