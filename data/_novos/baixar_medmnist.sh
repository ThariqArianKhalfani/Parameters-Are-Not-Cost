#!/bin/bash
# Baixa os MedMNIST (28x28) nao saturados para o programa XX (README 30.133): fonte publica Zenodo (a mesma do BloodMNIST), registro de md5 em inventario_medmnist.json
cd "$(dirname "$0")" || exit 1
for n in dermamnist organsmnist organcmnist retinamnist octmnist pathmnist tissuemnist; do
  mkdir -p "$n"
  if [ ! -s "$n/$n.npz" ]; then
    curl -sL --retry 3 --max-time 900 -o "$n/$n.npz.tmp" "https://zenodo.org/records/10519652/files/$n.npz" && mv "$n/$n.npz.tmp" "$n/$n.npz"
  fi
  echo "$n $(stat -c %s "$n/$n.npz" 2>/dev/null) $(md5sum "$n/$n.npz" 2>/dev/null | cut -d' ' -f1)" >> baixar_medmnist.log
done
echo "FIM" >> baixar_medmnist.log
