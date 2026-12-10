#pragma once

#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>

#include <deep_gemm/common.hpp>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/utils/exception.hpp>

#include "../utils/format.hpp"

namespace deep_gemm {

// Keep DeepJIT's hashing/backend, but avoid constructing its writable disk cache
// for binary wheels. Their lookup is confined to the installed package.
class AscendJIT {
    using Backend = deep_jit::Ascend;
    const deep_jit::Config config;
    const std::filesystem::path binary_root;
    const bool binary_only;
    std::optional<deep_jit::DiskCache> disk_cache;

    std::filesystem::path find_binary(const std::string& name, const std::string& key) const {
        const auto path = binary_root / "cache" / (name + "." + key);
        DJ_HOST_ASSERT(std::filesystem::is_regular_file(path / "kernel.o"),
                       "precompiled wheel has no binary for {} ({}); warm up this configuration "
                       "with the source wheel in the matching NPU/CANN environment and rebuild the cached wheel",
                       name, key);
        return path;
    }

public:
    using Kernel = Backend::Kernel;
    using CompilerOptions = Backend::CompilerOptions;
    using LaunchOptions = Backend::LaunchOptions;
    deep_jit::Env env;
    Backend::Device device;
    CompilerOptions default_compiler_options;
    LaunchOptions default_launch_options;
    Backend backend;
    deep_jit::Parser parser;
    deep_jit::MemCache<std::string, Kernel> mem_cache;
    deep_jit::hash::FNV1a hash_base;

    AscendJIT(const deep_jit::Config& config,
              const std::unordered_map<std::string, std::string>& header_hashes)
        : config(config), binary_root(config.python_library_root / "_precompiled"),
          binary_only(std::filesystem::is_regular_file(binary_root / "manifest.json")),
          env(config.env_prefix),
          default_compiler_options(CompilerOptions::default_options(env, device)),
          default_launch_options(LaunchOptions::default_options(env)),
          backend(env), parser(config.include_dirs, config.include_prefixes) {
        hash_base.update(config.extra_signature).update(backend.compiler_info.get_hash());
        if (binary_only) {
            DJ_HOST_ASSERT(not header_hashes.empty(), "precompiled wheel is missing header hashes");
            parser.cache = header_hashes;
        } else {
            disk_cache.emplace(deep_jit::DiskCache::from_env(env));
        }
    }

    std::shared_ptr<Kernel> compile(const std::string& name, const std::string& source,
                                    const CompilerOptions& overrides = {}) {
        const auto options = default_compiler_options.override_with(overrides);
        const auto key = cache_key(source, options);
        return mem_cache.get_or_create(key, [&] {
            return Backend::load(resolve_binary(name, source, key, options), env);
        });
    }

    std::filesystem::path compile_without_load(const std::string& name, const std::string& source,
                                               const CompilerOptions& overrides = {}) {
        const auto options = default_compiler_options.override_with(overrides);
        return resolve_binary(name, source, cache_key(source, options), options);
    }

    template <typename... Args>
    void launch(const std::shared_ptr<Kernel>& kernel, const LaunchOptions& overrides, const Args&... args) {
        DJ_HOST_ASSERT(kernel != nullptr, "kernel must not be null");
        kernel->launch(default_launch_options.override_with(overrides), args...);
    }

private:
    std::string cache_key(const std::string& source, const CompilerOptions& options) {
        auto hash = hash_base;
        options.update_hash(hash);
        return hash.update(options.get_post_hook_hash(config)).update(parser.parse_into_hash(source)).get_hex_digest();
    }

    std::filesystem::path resolve_binary(const std::string& name, const std::string& source,
                                         const std::string& key, const CompilerOptions& options) const {
        if (binary_only)
            return find_binary(name, key);
        auto entry = disk_cache->entry(name, key);
        if (entry.hit)
            return entry.path;
        backend.compile(source, entry.path, env, config, options);
        [[maybe_unused]] deep_jit::GilScopedRelease gil_release;
        return entry.commit();
    }
};

inline deep_jit::LazyInit<AscendJIT> jit(nullptr);

class Runtime {
    int num_sms = 0;
    int arch = 0;
    bool dry_run = false;
    bool deterministic_algorithms = false;

public:
    int get_npu_arch() const {
        return arch == 0 ? jit->device.get_npu_arch() : arch;
    }

    void set_npu_arch(const int& new_arch) {
        arch = new_arch;
        jit->default_compiler_options.arch = get_npu_arch();
    }

    int get_num_sms() const {
        return num_sms == 0 ? jit->device.get_num_sms() : num_sms;
    }

    void set_num_sms(const int& n) {
        DJ_HOST_ASSERT(n > 0 and n <= jit->device.get_num_sms());
        num_sms = n;
    }

    void set_dry_run(const bool value) {
        dry_run = value;
    }

    bool get_dry_run() const {
        return dry_run;
    }

    void use_deterministic_algorithms(const bool enabled) {
        deterministic_algorithms = enabled;
    }

    bool get_deterministic_algorithms() const {
        return deterministic_algorithms;
    }

    static constexpr int kMkAlignment = 256;

    static int get_mk_alignment_for_contiguous_layout() {
        return kMkAlignment;
    }

    static void set_mk_alignment_for_contiguous_layout(const int& mk_alignment) {
        if (mk_alignment != kMkAlignment)
            DJ_PANIC("mk_alignment is fixed at {} currently, but attempted to set it to {}", kMkAlignment, mk_alignment);
        DJ_HOST_ASSERT(mk_alignment % 64 == 0);
    }

    static int get_theoretical_mk_alignment_for_contiguous_layout() {
        return kMkAlignment;
    }
};

inline auto runtime = deep_jit::LazyInit<Runtime>([] { return std::make_shared<Runtime>(); });

inline void init_jit(const std::string& version, const std::string& library_root_path,
                     const std::unordered_map<std::string, std::string>& header_hashes = {}) {
    const auto library_root = std::filesystem::absolute(library_root_path).lexically_normal();
    const auto include_dir = library_root / "include";
    const deep_jit::Config config(library_root, "DG", version, {include_dir}, {"deep_gemm/"});

    jit = deep_jit::LazyInit<AscendJIT>([config, header_hashes] {
        auto jit_runtime = std::make_shared<AscendJIT>(config, header_hashes);
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back(
            "--cce-disable-vf-stack-reserved-ubuf");
        jit_runtime->default_compiler_options.extra_bisheng_flags.emplace_back("-std=c++20");
        if (deep_jit::get_env<bool>("DG_JIT_WITH_LINEINFO"))
            jit_runtime->default_compiler_options.debug_info = true;
        return jit_runtime;
    });
}

aclrtStream get_current_npu_stream();

// Replicate compact kernel arguments across kNumArgCopies x kArgCopyStrideBytes slices to avoid 96-core cold-L2 contention.
template <typename KernelPtr, typename Args>
inline void launch_replicated(const KernelPtr& kernel,
                              const deep_jit::ascend::LaunchOptions& options, const Args& args) {
    static_assert(std::is_trivially_copyable_v<Args> and sizeof(Args) <= kArgCopyStrideBytes and
                  alignof(Args) <= kArgCopyStrideBytes);
    struct alignas(kArgCopyStrideBytes) Slot { uint8_t bytes[kArgCopyStrideBytes]; };
    Slot slot{};
    std::memcpy(slot.bytes, &args, sizeof(args));
    std::array<Slot, kNumArgCopies> replicated;
    replicated.fill(slot);
    jit->launch(kernel, options, replicated);
}

} // namespace deep_gemm
