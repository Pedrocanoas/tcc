"""Mede o tempo de inferência por fotografia de cada modelo da tabela final
(model/README.md, "Resultados finais"), na GPU em que rodar (T4 no Kaggle).

Os checkpoints das rodadas finais não foram guardados, só os logs de
avaliação. Mas o custo de gerar uma legenda não depende do valor dos pesos,
só da arquitetura, da resolução de entrada, da precisão (fp32/fp16), do
número de beams e de quantos tokens são gerados. Por isso cada modelo é
montado com os pesos pré-treinados na mesma configuração da avaliação e
forçado a gerar, em cada foto, o mesmo número de tokens que o modelo
treinado gerou nela (contado nos eval_test.log e salvo em
src/data/comprimentos_teste.json). O BLIP sem fine-tuning roda de verdade,
sem forçar nada.

Mesmas fotos da avaliação de teste (a primeira foto de cada um dos 192
livros), uma por vez (batch 1), beam search com 4 beams. O tempo de cada
foto vai de abrir o arquivo até decodificar o texto, com
torch.cuda.synchronize() antes de parar o relógio.

Uso:
    # no Kaggle (só precisa das fotos; o JSON de comprimentos vem do repo)
    python -m src.benchmark_inference
    python -m src.benchmark_inference --modelos blip_384_congelado blip2_opt27b --limit 20

    # regerar o JSON a partir dos logs (local, uma vez)
    .venv/Scripts/python.exe -m src.benchmark_inference --gerar-comprimentos ../../resultados-tcc
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoTokenizer, BlipForConditionalGeneration, BlipProcessor

from src.config import BASE_MODEL, CHECKPOINTS_DIR, DATASET_RAW_DIR, TEST_MANIFEST

BLIP2_MODEL = "Salesforce/blip2-opt-2.7b"
COMPRIMENTOS_PATH = Path(__file__).resolve().parent / "data" / "comprimentos_teste.json"
MAX_NEW_TOKENS = 128  # o mesmo da avaliação (src.infer e --max-length do BLIP-2)
NUM_BEAMS = 4

# nome da pasta em resultados-tcc -> configuração de inferência. Congelado e
# "2 camadas destravadas" só diferem no treino: na inferência a conta é a mesma.
MODELOS = {
    "blip_sem_finetuning": {"tipo": "blip", "image_size": 384, "forcar": False},
    "blip_384_congelado": {"tipo": "blip", "image_size": 384, "forcar": True},
    "blip_384_2camadas": {"tipo": "blip", "image_size": 384, "forcar": True},
    "blip_576_congelado": {"tipo": "blip", "image_size": 576, "forcar": True},
    "blip_576_2camadas": {"tipo": "blip", "image_size": 576, "forcar": True},
    "blip2_opt27b": {"tipo": "blip2", "forcar": True},
}


def parse_generated(log_path: Path) -> dict[str, str]:
    """livro_id -> legenda gerada, no formato que src.evaluate e
    src.blip2_experiment gravam ("=== livroX (...) ===" / "gerado   : ...")."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    generated = {}
    for chunk in text.split("\n=== ")[1:]:
        livro_id = chunk.split(" ", 1)[0]
        _, _, rest = chunk.partition("gerado   : ")
        generated[livro_id] = rest.split("\n\n", 1)[0].rstrip("\n")
    return generated


def gerar_comprimentos(resultados_dir: Path) -> None:
    from src.evaluate import load_examples

    examples = load_examples(TEST_MANIFEST)
    tokenizers = {
        "blip": BlipProcessor.from_pretrained(BASE_MODEL).tokenizer,
        "blip2": AutoTokenizer.from_pretrained(BLIP2_MODEL),
    }
    comprimentos = {}
    for nome, cfg in MODELOS.items():
        if not cfg["forcar"]:
            continue
        generated = parse_generated(resultados_dir / nome / "eval_test.log")
        missing = [ex["livro_id"] for ex in examples if ex["livro_id"] not in generated]
        if missing:
            raise SystemExit(f"{nome}: {len(missing)} livros do teste fora do log (ex.: {missing[:3]})")
        tokenizer = tokenizers[cfg["tipo"]]
        # tokens do texto + o EOS que encerrou a geração, limitado ao máximo da avaliação
        comprimentos[nome] = {
            ex["livro_id"]: min(len(tokenizer(generated[ex["livro_id"]], add_special_tokens=False).input_ids) + 1, MAX_NEW_TOKENS)
            for ex in examples
        }
        valores = list(comprimentos[nome].values())
        print(f"{nome}: média {statistics.mean(valores):.1f} tokens, máx {max(valores)}")

    fotos = {ex["livro_id"]: ex["image"] for ex in examples}
    COMPRIMENTOS_PATH.write_text(
        json.dumps({"fotos": fotos, "comprimentos": comprimentos}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"{len(fotos)} fotos -> {COMPRIMENTOS_PATH}")


def load_blip(cfg: dict, device: torch.device):
    processor = BlipProcessor.from_pretrained(BASE_MODEL)
    processor.image_processor.size = {"height": cfg["image_size"], "width": cfg["image_size"]}
    model = BlipForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
    model.eval()
    interpolate = cfg["image_size"] != model.config.vision_config.image_size

    def gerar(image: Image.Image, n_tokens: int | None) -> str:
        inputs = processor(images=image, return_tensors="pt").to(device)
        length = {"max_new_tokens": n_tokens, "min_new_tokens": n_tokens} if n_tokens else {"max_new_tokens": MAX_NEW_TOKENS}
        with torch.no_grad():
            output_ids = model.generate(**inputs, num_beams=NUM_BEAMS, interpolate_pos_encoding=interpolate, **length)
        return processor.decode(output_ids[0], skip_special_tokens=True)

    return model, gerar


def load_blip2(device: torch.device):
    """Como em src.blip2_experiment: visão e OPT em fp16, Q-Former e projeção
    em fp32 sob autocast, LoRA (r=16) sem mesclar nos q_proj/v_proj do OPT."""
    from peft import LoraConfig, get_peft_model
    from transformers import Blip2ForConditionalGeneration, Blip2Processor

    use_amp = device.type == "cuda"
    processor = Blip2Processor.from_pretrained(BLIP2_MODEL)
    model = Blip2ForConditionalGeneration.from_pretrained(
        BLIP2_MODEL, torch_dtype=torch.float16 if use_amp else torch.float32
    )
    model.language_model = get_peft_model(
        model.language_model,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]),
    )
    model.qformer.float()
    model.language_projection.float()
    model.query_tokens.data = model.query_tokens.data.float()
    model.to(device)
    model.eval()

    def gerar(image: Image.Image, n_tokens: int) -> str:
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            output_ids = model.generate(
                **inputs,
                max_new_tokens=n_tokens,
                min_new_tokens=n_tokens,
                num_beams=NUM_BEAMS,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
        return processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

    return model, gerar


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def medir(nome: str, fotos: dict[str, str], comprimentos: dict, device: torch.device, warmup: int) -> list[dict]:
    cfg = MODELOS[nome]
    model, gerar = load_blip(cfg, device) if cfg["tipo"] == "blip" else load_blip2(device)
    alvo = comprimentos.get(nome) if cfg["forcar"] else None

    def uma_foto(livro_id: str) -> tuple[float, str]:
        sync(device)
        inicio = time.perf_counter()
        # Image.open direto, como na avaliação das rodadas finais
        image = Image.open(DATASET_RAW_DIR / fotos[livro_id]).convert("RGB")
        caption = gerar(image, alvo[livro_id] if alvo else None)
        sync(device)
        return time.perf_counter() - inicio, caption

    livros = list(fotos)
    for livro_id in livros[:warmup]:
        uma_foto(livro_id)

    linhas = []
    for livro_id in livros:
        segundos, caption = uma_foto(livro_id)
        linhas.append({"modelo": nome, "livro_id": livro_id, "tokens_alvo": alvo[livro_id] if alvo else "", "segundos": segundos})
    print(f"  ex. ({livros[-1]}): {caption[:100]}", flush=True)

    del model, gerar
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return linhas


def resumo(linhas: list[dict]) -> dict:
    tempos = sorted(l["segundos"] for l in linhas)
    return {
        "fotos": len(tempos),
        "media": statistics.mean(tempos),
        "desvio": statistics.stdev(tempos) if len(tempos) > 1 else 0.0,
        "mediana": statistics.median(tempos),
        "p95": tempos[min(len(tempos) - 1, round(0.95 * (len(tempos) - 1)))],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelos", nargs="+", choices=list(MODELOS), default=list(MODELOS))
    parser.add_argument("--limit", type=int, default=None, help="mede só os N primeiros livros (teste rápido)")
    parser.add_argument("--warmup", type=int, default=3, help="fotos rodadas antes de medir, sem contar")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--saida", type=Path, default=CHECKPOINTS_DIR / "tempo_inferencia.csv")
    parser.add_argument(
        "--gerar-comprimentos",
        type=Path,
        metavar="RESULTADOS_DIR",
        help="em vez de medir, regera src/data/comprimentos_teste.json a partir dos eval_test.log",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.gerar_comprimentos:
        gerar_comprimentos(args.gerar_comprimentos)
        return

    device = torch.device(args.device)
    dados = json.loads(COMPRIMENTOS_PATH.read_text(encoding="utf-8"))
    fotos = dict(list(dados["fotos"].items())[: args.limit])
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"{gpu}, torch {torch.__version__}, transformers {transformers.__version__}, {len(fotos)} fotos", flush=True)

    todas, resumos = [], {}
    for nome in args.modelos:
        print(f"\n### {nome}", flush=True)
        linhas = medir(nome, fotos, dados["comprimentos"], device, args.warmup)
        todas.extend(linhas)
        resumos[nome] = resumo(linhas)
        r = resumos[nome]
        print(f"  {r['media']:.3f} s/foto (desvio {r['desvio']:.3f}, mediana {r['mediana']:.3f}, p95 {r['p95']:.3f})", flush=True)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with args.saida.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["modelo", "livro_id", "tokens_alvo", "segundos"])
        writer.writeheader()
        writer.writerows(todas)

    fmt = lambda x: f"{x:.2f}".replace(".", ",")
    print(f"\n{gpu}, batch 1, {NUM_BEAMS} beams, {len(fotos)} fotos (por foto em segundos)\n")
    print("| modelo | média | desvio | mediana | p95 |\n|---|---|---|---|---|")
    for nome, r in resumos.items():
        print(f"| {nome} | {fmt(r['media'])} | {fmt(r['desvio'])} | {fmt(r['mediana'])} | {fmt(r['p95'])} |")
    print(f"\ntempos por foto -> {args.saida}")


if __name__ == "__main__":
    main()
