{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [
    python312
    uv
  ];

  shellHook = ''
    export VIRTUAL_ENV="$PWD/.venv"

    if [ ! -d "$VIRTUAL_ENV" ]; then
      echo "Creating virtualenv..."
      uv venv --python python3.12 "$VIRTUAL_ENV"
    fi

    export PATH="$VIRTUAL_ENV/bin:$PATH"

    if [ ! -f "$VIRTUAL_ENV/.installed" ] || [ pyproject.toml -nt "$VIRTUAL_ENV/.installed" ]; then
      echo "Installing dependencies..."
      uv pip install -e .
      touch "$VIRTUAL_ENV/.installed"
    fi

    if [ -f .env ]; then
      set -a
      source .env
      set +a
    fi

    echo "decisionr dev shell ready"
    echo "Run: python -m decisionr.main"
  '';
}
