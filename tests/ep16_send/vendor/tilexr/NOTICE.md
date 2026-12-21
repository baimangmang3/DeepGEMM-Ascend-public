# TileXR 校时发行包

此目录收录用户提供的 tilexr_0.3.zip 中的二进制 wheel 及随包说明。
wheel 适用于 Linux aarch64、CPython 3.12，包内包含校时扩展、三个 Host 库和两个设备 .o。
随包文档标注的测试环境为 Ascend950/A5、CANN9.2、Python3.12.13、
PyTorch2.10.0、torch_npu2.10.0.post7、glibc2.35。

安装前在此目录执行校验，然后用目标 Python 安装。

    sha256sum --check SHA256SUMS
    python3.12 -m pip install --no-deps ./tilexr-0.3.0-cp312-cp312-linux_aarch64.whl

在 benchmark 中添加 --clock-backend tilexr 使用此包。默认仍使用 DeepGEMM ClockAlign。
此包的基础 Session 接口用于本用例，未要求 0.4 的独立 clock_validation 模块。

wheel SHA256 为 42a2ee8b007684b19d84b3883fcf5ab6cb39638b8265fa123916cfbc60f5beaa。
原始归档 SHA256 为 46846d54ae257eb4b613d1910a4717d67c9d92dac0c4a4f7f18598025be8ae18。
构建提交未确认，未将此 wheel 声称为 PR 当前 head 的构建产物。
provenance.json 保存来源，UPSTREAM_README.md 与 UPSTREAM_TEST_REPORT.md 为归档自带材料，
SHA256SUMS.upstream 为原始清单。

上游项目为 https://github.com/LingquLab/TileXR ，相关功能位于 PR #276。
LICENSE 保留上游 CANN Open Software License Agreement Version 2.0 及版权说明。

本目录的静态检查只能确认文件校验和、wheel ABI 标签与 ELF 架构。
本 benchmark 已在两台 Ascend950DT、CANN9.3.0.P257 容器中安装、导入并完成
EP16 三项用例，每项30轮采样。详情见 ../../VALIDATION.md。
随包测试报告仅描述其原有测试，当前用例证据以该验证记录为准。
