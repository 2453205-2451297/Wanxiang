# 课程作业代码与运行说明

课程代码统一在 `main` 分支维护。根目录保留上游项目及来源说明，`coursework/` 保存本组第三题方案和滚动评估。课程报告、汇报稿与成员分工仍单独整理。

本目录只保存小组新增的课程作业代码和说明。任务一、二使用仓库现有的上游 Route B 实现与数据，不复制整套上游源码。课程报告和汇报稿不在此目录。

## 任务一、二：Route B

在仓库根目录打开 PowerShell，进入现有的上游包目录：

    cd packages/energy-expert

用上游锁文件安装环境：

    python -m pip install uv
    uv sync --locked --group dev

任务一复现 SeasonalNaive 与 AutoRidge 的 96 步滚动预测：

    uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot --output outputs/coursework_task1

任务二比较 SeasonalNaive、Theta 和 AutoRidge。96 步场景：

    uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive Theta AutoRidge --h 96 --step 96 --season-length 96 --min-train-size 8713 --num-samples 3 --top-k 3 --plot --output outputs/coursework_task2_h96

192 步场景：

    uv run python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive Theta AutoRidge --h 192 --step 192 --season-length 96 --min-train-size 7945 --num-samples 3 --top-k 3 --plot --output outputs/coursework_task2_h192

结果目录由命令生成。当前的路线 B 实验是在继承 Anaconda 全局包的环境中完成，尚未在上游锁定环境中复跑。

## 任务三：学生包方案

- solution.py 是小组新增的逐场站滞后增强二次岭回归。它使用次日 NWP 辐照度、二次项和前一天同一时刻的实测功率，三者均符合预测时的信息限制。
- experiments/task3_rolling_eval.py 是四个时间起点上的滚动评估和特征消融。
- requirements.txt 列出第三题代码的直接依赖。

学生包的 run.py 和 train.csv 来自课程发放的 Wanxiang_PV_Student.zip，这里没有重复提交这些文件。运行前将学生包解压到 coursework/run/，然后把本目录中的 solution.py 放到 coursework/run/solution.py，并把 experiments/task3_rolling_eval.py 复制到 coursework/run/experiments/task3_rolling_eval.py。课程包的 run.py 和 train.csv 保持原样。

    cd coursework/run
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r ..\requirements.txt
    python run.py
    python experiments/task3_rolling_eval.py

当前候选方案使用 forecast 中的 nwp_ghi 和 history 中前一天同一时刻的 96 个功率值，并检查时间戳、场站和容量有效性。固定本地验证结果为 1.6718%，原始线性基线为 1.8383%，SeasonalNaive 为 2.4727%。四个滚动起点的平均 nMAE 为 2.30930%，旧二次方案为 2.36075%，原线性基线为 2.41999%。这些是公开训练集上的本地结果，正式盲测真值不可见。

当前岭参数固定为 alpha=10。试过只用训练期末尾四个滚动窗口在 alpha={0.1, 1, 10, 100, 1000} 中逐场站选择参数，但该方法在固定验证上为 1.7397%，四起点平均为 2.49717%，均劣于固定 alpha=10，所以没有保留自动调参。

coursework/.gitignore 会忽略本地解压的课程包、虚拟环境和缓存。

## 仓库清理范围

本交付版本移除了上游 `packages/energy-expert/tests/`、历史实验补算脚本、旧验证记录与开发钩子配置，并同步移除了 CI 中引用已删除套件的任务。`uv.lock` 和依赖定义保持一致，当前安装命令继续使用原锁文件。

`eneygyexpert/test_rolling.py` 是路线 B 的滚动评估运行模块，`experiments/task3_rolling_eval.py` 是作业第三题的评估与消融入口，均保留。基础流程检查 `examples/quickstart.py`、文档中的 Agent 接口示例、原始数据与许可证也保留。
