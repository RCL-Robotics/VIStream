#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ov_msckf {

template <typename Message, typename CameraView>
std::vector<Message> serial_camera_tail(const std::vector<Message> &messages, size_t current, CameraView &camera_view) {
  const auto &first = messages.at(current);
  size_t consumed = 0;
  for (size_t i = current; i > 0 && messages[i - 1].getTime() == first.getTime(); --i)
    if (messages[i - 1].getTopic() == first.getTopic())
      ++consumed;
  auto next = camera_view.begin();
  const auto end = camera_view.end();
  for (; consumed > 0; --consumed) {
    if (next == end)
      throw std::runtime_error("prefetch camera view omits consumed records");
    ++next;
  }
  return std::vector<Message>(next, end);
}

} // namespace ov_msckf
