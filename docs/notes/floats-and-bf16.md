# Floats and BF16: how bits become numbers

## 0. The problem we are solving
**A model is just a huge list of numbers (weights).**
Qwen3-0.6B's `model.safetensors` holds about **750 million numbers**.
Producing one token means doing math with *all* of them.

So we care about two things:
1. **Size:** how many bytes each number takes.
2. **Speed:** to generate each token, the CPU/GPU must **read every weight from memory**.
   Reading memory is the slowest part, so fewer bytes means faster generation.

| Format | Bytes per number | Whole model | |
|---|---|---|---|
| FP32 (`float`) | 4 | ~3.0 GB | precise, but big and slow to read |
| **BF16** | **2** | **~1.5 GB** | half the size, so about 2× less to read per token |

Neural networks don't need FP32's precision. They work fine with about 2–3 correct decimal digits.
So the model is stored in **BF16**: half the memory, about twice as fast to read, and the results are nearly identical.

**But C++ can't do math on BF16.** There is no BF16 type in C++, and this laptop's CPU has no BF16 math
instructions (it has AVX2 but not AVX-512 BF16). So the engine must:
```
read BF16 from the file  →  convert to float  →  do the math in float
```
That conversion is `bf16_to_f32`. The reverse, `f32_to_bf16`, is for tests and later for saving memory
(for example, storing the KV cache in BF16).

To write those two functions, you need to know how a float is built from bits. That's the rest of this note.

Why BF16 and not FP16, which is also 2 bytes? FP16 has only 5 exponent bits, so its biggest number is 65504
and large values overflow. BF16 keeps FP32's 8 exponent bits, so it has the **same range** as FP32,
just fewer digits. That's what makes the conversion a simple bit shift (section 4).

## 1. A float is scientific notation, in binary
In decimal you can write a number as `-3.14 × 10²`. A float does the same in base 2:

```
value = (sign) × 1.mantissa × 2^exponent
```

So a float stores three pieces:

```
            sign   exponent    mantissa
FP32 (32):  [1]    [8 bits]    [23 bits]
BF16 (16):  [1]    [8 bits]    [7 bits]
```
- **sign:** 0 = positive, 1 = negative
- **exponent:** which power of 2 (stored with a bias of 127; see below)
- **mantissa:** the digits after the point in `1.xxxx`, in binary

## 2. Where 127 comes from (the "bias")
Exponents must be able to go **negative**, for small numbers:
```
4.0 = 1.0 × 2²     exponent +2
1.0 = 1.0 × 2⁰     exponent  0
0.5 = 1.0 × 2⁻¹    exponent −1
```
But 8 bits can only hold the whole numbers **0 to 255**, with no negatives.

The trick: **add 127 before storing, and subtract 127 when reading.**
```
real exponent   stored (+127)
     −2             125
     −1             126
      0             127
     +1             128
     +2             129
```
127 is the **middle** of 0..255 (2⁸⁻¹ − 1), so there is about as much room for negative exponents (tiny numbers) as positive ones (huge numbers).

Special cases: stored **0** means zero or "subnormal" tiny numbers, and stored **255** means infinity or NaN. The subtract-127 rule is for stored values 1 to 254.

Side benefit: a bigger stored exponent always means a bigger number, so the hardware can compare positive floats like plain integers.

## 3. Decode BF16 `0x4049` by hand
Hex to binary (each hex digit is 4 bits):
```
0x4049 = 0100 0000 0100 1001
```
Split it into the three parts:
```
0 | 1000 0000 | 100 1001
sign exponent   mantissa
```
- sign 0, so **positive**
- exponent `10000000` = 128, and 128 − 127 = 1, so **× 2¹ = × 2**
- mantissa `1001001`, so the significand is `1.1001001` in binary:
  places after the point are worth 1/2, 1/4, 1/8, 1/16, 1/32, 1/64, 1/128
  ```
  1.1001001 = 1 + 1/2 + 1/16 + 1/128 = 1.5703125
  ```
**value = 2 × 1.5703125 = 3.140625**

More examples:
```
1.0  = 0x3F80 = 0 | 01111111 | 0000000   exponent 127 → 2⁰
2.0  = 0x4000 = 0 | 10000000 | 0000000   exponent 128 → 2¹
0.5  = 0x3F00 = 0 | 01111110 | 0000000   exponent 126 → 2⁻¹
-2.0 = 0xC000 = 1 | 10000000 | 0000000   sign 1 → negative
```

## 4. Why shifting by 16 converts between BF16 and FP32
The sign and exponent sit in the **same place** in both formats. BF16's mantissa is just FP32's mantissa **cut short**:
```
FP32:  [s][eeeeeeee][mmmmmmm mmmmmmmmmmmmmmmm]
BF16:  [s][eeeeeeee][mmmmmmm]
       └──── first 16 bits ───┘
```
**BF16 = the first 16 bits of an FP32.**

- **BF16 → FP32: `<< 16`.** Move the 16 bits to the top and fill the bottom with zeros.
  The value is unchanged, the same way 3.14 = 3.140000. This is exact.
  ```
  0x4049 → 0x40490000
  ```
- **FP32 → BF16: `>> 16`.** Keep the top 16 bits and drop the last 16 mantissa bits.
  This loses precision, like turning 3.14159265 into 3.141.

In C++, use `std::memcpy` to move bits between `float` and `uint32_t`.
A pointer cast like `*(uint32_t*)&f` is undefined behavior.

## 5. Why FP32 → BF16 needs rounding
Plain `>> 16` **chops**, which always rounds toward zero:
```
FP32 0x3F81FFFF = 1.01562488
chop     → 0x3F81 = 1.0078125   ❌ far (off by 0.0078)
nearest  → 0x3F82 = 1.015625    ✅ close (off by 0.0000001)
```
Rounding in decimal means **add half, then cut**: 1.7 + 0.5 = 2.2, cut → 2.
For bits: "half" of the dropped 16 bits is `0x8000`, so add it, then `>> 16`.

**Ties** (the dropped bits are exactly `0x8000`, exactly halfway): IEEE rounds to the **even** result (last bit 0),
so ties don't always round the same way and add up into a bias. Python's `round()` does the same: round(0.5)=0, round(1.5)=2, round(2.5)=2.

Formula for round-to-nearest-even:
```
lsb  = (bits >> 16) & 1        // last bit of the part we keep: 1 = odd
bits = bits + 0x7FFF + lsb
bits = bits >> 16
```
- not a tie: adding 0x7FFF or 0x8000 makes no difference, so it rounds normally
- tie, kept part odd: + 0x8000 carries up, so it lands on even
- tie, kept part even: + 0x7FFF doesn't carry, so it stays even

### Traced examples
Read `3F81 . 8000` as "kept part . dropped part", with an imaginary point between the halves (like 2.5).
`0x8000` in the dropped part means exactly half (".5").

| Input | Like | lsb | after `+ 0x7FFF + lsb` | `>> 16` | What happened |
|---|---|---|---|---|---|
| `3F80 . 0000` | 2.0 | 0 | `3F80 . 7FFF` | `3F80` | nothing to round |
| `3F81 . 1234` | 2.07 | 1 | `3F81 . 9234` | `3F81` | below half → down |
| `3F81 . 7FFF` | 2.4999 | 1 | `3F81 . FFFF` | `3F81` | just below half → down (misses the carry) |
| `3F81 . FFFF` | 2.9999 | 1 | `3F82 . 7FFF` | `3F82` | above half → up (carry) |
| `3F81 . 8000` | 2.5 tie | 1 | `3F82 . 0000` | `3F82` | tie, odd → up to even |
| `3F80 . 8000` | 2.5 tie | 0 | `3F80 . FFFF` | `3F80` | tie, even → stays even |
| `3F7F . FFFF` | 0.99999994 | 1 | `3F80 . 7FFF` | `3F80` (=1.0) | carry flows into the exponent |

The addition always adds about half. If the dropped part was at least half, it carries into the kept part (round up);
otherwise the kept part is unchanged (round down). `lsb` only matters for an exact tie.

## 6. Test values
| FP32 bits | value | correct BF16 |
|---|---|---|
| `0x3F800000` | 1.0 | `0x3F80` |
| `0xC0000000` | -2.0 | `0xC000` |
| `0x3F81FFFF` | 1.01562488 | `0x3F82` (rounds up) |
| `0x3F808000` | 1.00390625 | `0x3F80` (tie, stays even) |
| `0x3F818000` | 1.01171875 | `0x3F82` (tie, goes to even) |
