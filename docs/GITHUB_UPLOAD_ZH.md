# 将 Paper 1 代码上传到 GitHub

## 1. 先确认上传内容

上传整个 `kgnet-paper1-v3` 文件夹，而不是整个 Codex 工作区。这里包含正文和补充材料对应的源代码、notebook、冻结 KGNet 系数、测试输入、已验收数据、许可及复现说明。

不要上传 `.venv`、本地 `outputs`、`runs`、下载的 `external`、训练中的 resume 检查点、审稿邮件、论文草稿或个人令牌。提供的 `.gitignore` 已屏蔽这些目录。论文 PDF 没有放入代码包。

建议先建 **Private** 仓库，和老师确认整理范围后再公开。创建或公开 GitHub 仓库不会自动产生 Zenodo DOI；不要先填写不存在的 DOI。

## 2. 推荐方式：GitHub Desktop

1. 安装 Git 和 GitHub Desktop，在 Desktop 中登录自己的 GitHub 账号。
2. 在 GitHub Desktop 中选择 **File > Add local repository**，选择解压后的 `kgnet-paper1-v3` 文件夹。
3. 如果提示不是 Git 仓库，点击 **create a repository here**。注意仓库路径仍是该文件夹，不要又创建一个同名嵌套文件夹。
4. 在 Changes 中检查文件清单。应看到 `README.md`、`kgnet`、`kgnet_paper`、`notebooks`、`experiments`、`models`、`data` 等；不应该看到 `.venv` 或 `outputs`。
5. Summary 写 `Prepare Paper 1 v3 reproducibility release`，点击 **Commit to main**。
6. 点击 **Publish repository**。仓库名可用 `KGNet-Paper1`；勾选 **Keep this code private**；确认账号和路径后再发布。
7. 打开 GitHub 网页检查目录、README 和 notebook 是否显示。将地址发送给老师。需要共享私有仓库时，在 **Settings > Collaborators** 邀请指定账号；不要只发送一个别人无权访问的私有链接。
8. 后续修改后，在 Desktop 中提交，再点击 **Push origin**。不要每次重新创建仓库。

## 3. VS Code 终端方式

下面命令在 VS Code 菜单 **Terminal > New Terminal** 打开的 PowerShell 终端运行，**不是 ipynb 代码单元，也不是 `%run`**。路径有空格，保留双引号。

```powershell
Set-Location "C:\Users\Zexuan Xu\Documents\Codex\2026-05-25\files-mentioned-by-the-user-bin\kgnet-paper1-v3"
git --version
git init -b main
git status
```

若 Git 要求配置身份，填写你自己的名字及 GitHub 关联邮箱，也可以使用 GitHub 提供的 noreply 邮箱。不要照抄别人的邮箱。

```powershell
git config user.name "Zexuan Xu"
# 在下一行填你实际使用的邮箱
git config user.email "YOUR_GITHUB_EMAIL"
git add .
git diff --cached --stat
git commit -m "Prepare Paper 1 v3 reproducibility release"
```

到 GitHub 网页点击 **New repository**，创建 `KGNet-Paper1`，建议 Private。此时**不要另外勾选** Add README、license 或 gitignore，因为本地已有。

用新仓库页面提供的实际地址替换下面的 `YOUR_ACCOUNT`。没有替换前不要执行。

```powershell
git remote add origin https://github.com/YOUR_ACCOUNT/KGNet-Paper1.git
git remote -v
git push -u origin main
```

首次 HTTPS 推送通常会打开浏览器登录。GitHub 不接受账号密码作为 Git 的 HTTPS 密码；按 Git Credential Manager 的登录界面操作。**不要把访问令牌写在远程地址、notebook、脚本或截图中。**

若已有 `origin`，先看 `git remote -v`，不要盲目覆盖。若远程已有文件/提交，也不要用 `--force`；先克隆远程仓库，把本包内容放入克隆目录，再提交，避免覆盖老师的改动。

## 4. 大文件和数据

网页拖拽上传单文件上限为 25 MiB；普通 Git 对超过 100 MiB 的单文件有硬限制。包中的 bracket 参考数据约 71.6 MiB，因此**不要用网页拖拽上传整个目录**；使用 Desktop/Git 推送。它低于 100 MiB，但 Git 可能给出超过 50 MiB 的体积提示，这是预期的。

本包没有自动启用 Git LFS，也没有自动上传大型神经网络权重。冻结 KGNet 系数已包含，已验收的神经网络统计也已包含；神经网络重新训练入口另行提供。将来要提供大型网络权重，优先放到 GitHub Release 或论文数据仓库，并附 SHA-256 与下载步骤；若采用 LFS，要先确认配额和协作者的下载方式，不能把占位指针当成模型文件。

不要反复提交大型训练检查点，否则即使从最新版本删去，也仍然占用 Git 历史。需要删除历史大文件时先备份并单独处理，不要随意强推。

## 5. 上传后验证

换一个空目录重新 clone 仓库，按 README 创建环境，然后运行：

```powershell
python -m pip install -e . --no-deps
python -m kgnet_paper verify
python -m unittest discover -s tests -v
python -m kgnet_paper run grid --domain square --M 64 --count 2
```

在 VS Code 打开 `notebooks/00_Quickstart.ipynb`，确认选择了新环境。长训练开关默认关闭；确认无其他 GPU 任务后再启动。论文的毫秒计时不能保证在其他硬件上逐数字一致，精度也应按浮点误差/参考解分辨率判断，而不是要求所有 CSV 字节完全一致。

## 6. 稳定版本

与老师确认后，可创建 `v0.3.0` 标签和 GitHub Release，记录代码版本、数据版本及测试情况。公开仓库/Release 前再核对作者、许可、第三方代码和需要匿名的信息。`CITATION.cff` 已有 ORCID，但没有虚构 DOI。后续有正式 DOI 或论文信息再更新。

上传后，把论文 Code Availability 中的仓库占位符换成实际地址，最好注明 Release 标签/commit；只有完成数据仓库存档并取得 DOI 后才填 DOI。不要更改 `.gitattributes` 的换行策略，否则跨系统 checkout 可能使已存 SHA-256 校验失效。自定义修改后需要把它们与原始发布版本区分开。

官方说明：
- [上传本地代码](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
- [GitHub Desktop 发布已有项目](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-an-existing-project-to-github-using-github-desktop?platform=windows)
- [GitHub 文件大小限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
- [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)
