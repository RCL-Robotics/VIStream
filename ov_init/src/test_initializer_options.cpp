#include "init/InertialInitializerOptions.h"

#include <gtest/gtest.h>

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace ov_init {
namespace {

std::shared_ptr<ov_core::YamlParser> write_config(const std::string &name, const std::string &body) {
  const std::string path = testing::TempDir() + name;
  std::ofstream file(path);
  file << "%YAML:1.0\n" << body;
  file.close();
  return std::make_shared<ov_core::YamlParser>(path);
}

TEST(InertialInitializerOptions, LegacyKeyTableCoversEveryRenamedFF3DKey) {
  const auto keys = InertialInitializerOptions::legacy_ff3d_config_keys();
  ASSERT_EQ(keys.size(), 13u);
  for (const auto &key : keys) {
    EXPECT_EQ(key.first.find("ff3d"), std::string::npos) << key.first;
    EXPECT_NE(key.second.find("ff3d"), std::string::npos) << key.second;
  }
  EXPECT_EQ(keys.back().second, "ff3d_target_size");
}

TEST(InertialInitializerOptions, LegacyFF3DKeyIsRejectedWithRenameHint) {
  for (const auto &key : InertialInitializerOptions::legacy_ff3d_config_keys()) {
    const auto parser = write_config("legacy_" + key.second + ".yaml", key.first + ": 1\n");
    try {
      InertialInitializerOptions::reject_legacy_ff3d_config_keys(*parser);
      ADD_FAILURE() << "legacy key " << key.first << " was accepted";
    } catch (const std::invalid_argument &error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("Legacy config key '" + key.first + "' was renamed to '" + key.second + "'"),
                std::string::npos)
          << message;
    }
  }
}

TEST(InertialInitializerOptionsDeathTest, LegacyFF3DKeyStopsInitializerLoad) {
  const auto parser = write_config("legacy_wait_timeout.yaml",
                                   InertialInitializerOptions::legacy_ff3d_config_keys().front().first + ": 5.0\n");
  InertialInitializerOptions options;
  EXPECT_EXIT(options.print_and_load_initializer(parser), testing::ExitedWithCode(EXIT_FAILURE), "");
}

TEST(InertialInitializerOptions, CurrentFF3DKeysLoad) {
  const auto parser = write_config("current_ff3d_keys.yaml", "init_ff3d_wait_timeout: 12.5\n"
                                                             "init_ff3d_points_per_frame: 40\n"
                                                             "init_ff3d_ransac_seed: 7\n"
                                                             "init_ff3d_feature_pc_constraint_weight: 0.25\n"
                                                             "ff3d_target_size: 392\n");
  EXPECT_NO_THROW(InertialInitializerOptions::reject_legacy_ff3d_config_keys(*parser));

  InertialInitializerOptions options;
  options.print_and_load_initializer(parser);
  EXPECT_DOUBLE_EQ(options.init_ff3d_wait_timeout, 12.5);
  EXPECT_EQ(options.init_ff3d_points_per_frame, 40);
  EXPECT_EQ(options.init_ff3d_ransac_seed, 7);
  EXPECT_DOUBLE_EQ(options.init_ff3d_feature_pc_constraint_weight, 0.25);
  EXPECT_EQ(options.ff3d_target_size, 392);
}

} // namespace
} // namespace ov_init

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
