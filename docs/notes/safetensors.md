# The safetensors file format

Checked against the official spec (huggingface/safetensors README) and the real bytes of our
`models/Qwen3-0.6B/model.safetensors`.

## The problem
A trained model is many arrays of numbers (311 for Qwen3-0.6B). We need to save them in one file and later
find each one again: its name, shape, number type, and where its bytes are.

Why "safe"? PyTorch's older format used Python's *pickle*, which can run code while loading, so a bad
model file could attack your computer. A safetensors file holds only text and numbers, never code.

## The layout: 3 parts
```
byte 0        byte 8                       byte 35560                     end of file
| header size | header (JSON text)         | data (all weights)           |
| 8 bytes     | 35552 bytes                | 1503264768 bytes             |
```
8 + 35552 + 1503264768 = 1503300328, exactly the size of our file.

### Part 1: header size (8 bytes)
The real bytes: `e0 8a 00 00 00 00 00 00`.
Little-endian means the smallest part comes first, so read them backwards: `0x8ae0` = 35552.

### Part 2: header (JSON text)
One entry per tensor:
```json
"model.layers.0.input_layernorm.weight": {
  "dtype": "BF16", "shape": [1024], "data_offsets": [622329856, 622331904]
}
```
- name: which weight it is
- `dtype`: the number type (BF16 = 2 bytes each)
- `shape`: the size of each dimension
- `data_offsets`: [begin, end) of its bytes, **counted from the start of part 3**, not from the start of the file

`__metadata__` is an optional note about the file, not a tensor.
The header may end with spaces (padding). JSON parsers ignore them.

### Part 3: data
All the numbers, back to back with no gaps. Little-endian, row-major (row 0 first, then row 1, ...).

## Finding a tensor's bytes
```
data_start       = 8 + header_size       = 8 + 35552            = 35560
position in file = data_start + begin    = 35560 + 622329856    = 622365416
size in bytes    = end - begin           = 622331904 - 622329856 = 2048
check            = numel * 2             = 1024 * 2              = 2048  (OK)
```

## Reading the first number by hand
The bytes at position 622365416 are `0b 3e`. Little-endian, so the BF16 value is `0x3E0B`:
```
0x3E0B = 0 | 01111100 | 0001011
sign 0, exponent 124 - 127 = -3, mantissa 1 + 11/128 = 1.0859375
value = 1.0859375 / 8 = 0.1357421875
```
