#!/bin/bash
# 修复虚拟环境的脚本
# 选项1: 重新创建虚拟环境使用Python 3.10
# 选项2: 修复现有虚拟环境指向Python 3.10

VENV_DIR="/home/tione/notebook/tinghan.feng/mt/pai_venv"
PYTHON_VERSION="3.10"

echo "当前虚拟环境: $VENV_DIR"
echo "系统Python版本: $(python3 --version)"

# 检查虚拟环境是否存在
if [ ! -d "$VENV_DIR" ]; then
    echo "错误: 虚拟环境不存在: $VENV_DIR"
    exit 1
fi

echo ""
echo "请选择修复方案:"
echo "1. 重新创建虚拟环境（推荐，但会丢失已安装的包）"
echo "2. 修复现有虚拟环境，指向Python 3.10（可能不兼容）"
echo "3. 安装Python 3.11（需要管理员权限）"
read -p "请输入选项 (1/2/3): " choice

case $choice in
    1)
        echo "正在备份虚拟环境..."
        if [ -d "${VENV_DIR}.backup" ]; then
            rm -rf "${VENV_DIR}.backup"
        fi
        mv "$VENV_DIR" "${VENV_DIR}.backup"
        
        echo "正在使用Python 3.10重新创建虚拟环境..."
        python3 -m venv "$VENV_DIR"
        
        echo "虚拟环境已重新创建！"
        echo "请运行: source $VENV_DIR/bin/activate"
        echo "然后重新安装所需的包"
        ;;
    2)
        echo "正在修复虚拟环境符号链接..."
        
        # 备份原始文件
        if [ ! -d "${VENV_DIR}.backup" ]; then
            cp -r "$VENV_DIR" "${VENV_DIR}.backup"
        fi
        
        # 修复符号链接
        cd "$VENV_DIR/bin"
        rm -f python python3 python3.11
        ln -s /usr/bin/python3 python
        ln -s /usr/bin/python3 python3
        ln -s /usr/bin/python3 python3.11
        
        # 修复pip和其他脚本的shebang
        for file in pip* easy_install*; do
            if [ -f "$file" ]; then
                sed -i '1s|.*|#!/usr/bin/python3|' "$file"
            fi
        done
        
        echo "虚拟环境已修复！"
        echo "警告: 这可能导致包不兼容，建议重新安装包"
        echo "请运行: source $VENV_DIR/bin/activate"
        ;;
    3)
        echo "尝试安装Python 3.11..."
        echo "这需要管理员权限，请运行:"
        echo "sudo apt update"
        echo "sudo apt install python3.11 python3.11-venv python3.11-dev"
        ;;
    *)
        echo "无效选项"
        exit 1
        ;;
esac

