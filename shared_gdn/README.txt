辅助标准库数学参考
==================

本目录保留迁移前独立编写的数学参考、参数布局、状态工具及固定数值fixture。
它不是官方FLA软件包，不用于官方FLA速度对比，也不能代替GPU精度验收。
主精度/速度脚本见 ../shared_gdn_cuda/torch/，实际导入机器上安装的官方FLA。

运行辅助对照：
  python shared_gdn_cuda/verify.py --report shared_gdn_cuda/results/verification_cpu.json

上游来源URL、commit和hash在upstream/manifest.json；本分支不分发上游源码正文。
fixtures/official_same_weights.json为先前环境产生的数值fixture，含实际权重、
输入、输出/参数/输入梯度及生成方式；它没有声称运行过PyTorch/FLA CUDA。
