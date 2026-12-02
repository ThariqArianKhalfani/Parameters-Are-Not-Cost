#!/bin/bash
# Baixa os 3 datasets novos da onda B do programa XX (README 30.134): Imagenette (fast.ai), Oxford-IIIT Pets (imagens + anotacoes) e STL-10. Tiny-ImageNet 32x32 ja existe (data/tin32_png.npz). md5 em baixar_onda_b.log
cd "$(dirname "$0")" || exit 1
get() { # url arquivo
  if [ ! -s "$2" ]; then curl -sL --retry 3 --max-time 7200 -o "$2.tmp" "$1" && mv "$2.tmp" "$2"; fi
  echo "$2 $(stat -c %s "$2" 2>/dev/null) $(md5sum "$2" 2>/dev/null | cut -d' ' -f1)" >> baixar_onda_b.log
}
get "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz" imagenette2-160.tgz
get "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz" annotations.tar.gz
get "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz" images.tar.gz
get "https://cs.stanford.edu/~acoates/stl10/stl10_binary.tar.gz" stl10_binary.tar.gz
echo "FIM" >> baixar_onda_b.log
