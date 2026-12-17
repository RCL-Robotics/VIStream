#!/bin/bash
# Format the C++ sources with the repository .clang-format (needs clang-format).

for package in ov_core ov_eval ov_init ov_msckf; do
  find "$package/" -regex '.*\.\(cpp\|hpp\|cu\|c\|h\)' -exec clang-format -style=file -i {} \;
done
