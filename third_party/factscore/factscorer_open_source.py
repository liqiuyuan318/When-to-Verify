import argparse
import json
import logging
import os
import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from factscore.abstain_detection import is_response_abstained
from factscore.npm import NPM
from factscore.retrieval import DocDB, Retrieval


# =========================
# Basic helpers
# =========================

def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def clean_fact(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^\s*[-*\d.)]+\s*", "", text)
    text = text.strip(" \t\r\n\"'")
    if text and not text.endswith((".", "!", "?")):
        text += "."
    return text


def normalize_bool_from_text(text: str) -> Optional[bool]:
    t = str(text or "").strip().lower()
    t = t.translate(str.maketrans("", "", string.punctuation))
    toks = t.split()

    if "true" in toks and "false" not in toks:
        return True
    if "false" in toks and "true" not in toks:
        return False

    if "supported" in toks and "unsupported" not in toks:
        return True
    if "unsupported" in toks or ("not" in toks and "supported" in toks):
        return False

    if "yes" in toks and "no" not in toks:
        return True
    if "no" in toks and "yes" not in toks:
        return False

    # Conservative fallback.
    if any(x in toks for x in ["unknown", "insufficient", "cannot", "unverified"]):
        return False

    return None


# =========================
# Local HuggingFace causal LM
# =========================

class LocalCausalLM:
    def __init__(
        self,
        model_name_or_path: str,
        cache_file: Optional[str] = None,
        device: str = "auto",
        max_length: int = 4096,
        torch_dtype: str = "float16",
    ):
        self.model_name_or_path = model_name_or_path
        self.cache_file = cache_file
        self.device_arg = device
        self.max_length = max_length
        self.torch_dtype = torch_dtype

        self.tokenizer = None
        self.model = None
        self.cache_dict = {}

        if cache_file and os.path.exists(cache_file):
            try:
                import pickle
                with open(cache_file, "rb") as f:
                    self.cache_dict = pickle.load(f)
                logging.info(f"Loaded LM cache from {cache_file}")
            except Exception as e:
                logging.warning(f"Failed to load cache {cache_file}: {e}")
                self.cache_dict = {}

    def save_cache(self):
        if not self.cache_file:
            return
        try:
            import pickle
            ensure_dir(os.path.dirname(self.cache_file))
            with open(self.cache_file, "wb") as f:
                pickle.dump(self.cache_dict, f)
        except Exception as e:
            logging.warning(f"Failed to save cache {self.cache_file}: {e}")

    def load_model(self):
        if self.model is not None:
            return

        dtype = torch.float16
        if self.torch_dtype == "bfloat16":
            dtype = torch.bfloat16
        elif self.torch_dtype == "float32":
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=True,
            use_fast=True,
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.tokenizer.padding_side = "left"

        kwargs = {
            "trust_remote_code": True,
            "torch_dtype": dtype if torch.cuda.is_available() else torch.float32,
        }

        if self.device_arg == "auto":
            kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            **kwargs,
        )

        if self.device_arg != "auto":
            self.model.to(torch.device(self.device_arg))

        self.model.eval()

    def _device(self):
        if self.model is None:
            self.load_model()
        device = getattr(self.model, "device", None)
        if device is None:
            device = next(self.model.parameters()).device
        return device

    def _render_prompt(self, prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> str:
        self.load_model()

        cache_key = prompt.strip() + f"_max{max_new_tokens}_sample{do_sample}_temp{temperature}_top{top_p}"
        if cache_key in self.cache_dict:
            return self.cache_dict[cache_key]

        rendered = self._render_prompt(prompt)

        # Important for verification prompts:
        # the atomic fact and "Answer:" appear at the END of a long retrieval prompt.
        # Default right truncation can remove the actual question and make the model
        # continue the context instead of answering True/False.
        old_truncation_side = getattr(self.tokenizer, "truncation_side", "right")
        self.tokenizer.truncation_side = "left"
        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        self.tokenizer.truncation_side = old_truncation_side
        encoded = {k: v.to(self._device()) for k, v in encoded.items()}

        input_len = encoded["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        output_ids = self.model.generate(**encoded, **gen_kwargs)
        decoded = self.tokenizer.decode(
            output_ids[0, input_len:],
            skip_special_tokens=True,
        ).strip()

        self.cache_dict[cache_key] = decoded
        return decoded


# =========================
# Local atomic fact generator
# =========================

class LocalAtomicFactGenerator:
    def __init__(
        self,
        lm: LocalCausalLM,
        max_new_tokens: int = 768,
    ):
        self.lm = lm
        self.max_new_tokens = max_new_tokens

    def build_prompt(self, sentence: str) -> str:
        return (
            "You are an atomic fact extractor for factuality evaluation.\n\n"
            "Task:\n"
            "Given one sentence from a biography, split it into atomic factual claims.\n"
            "Each atomic fact must contain exactly one verifiable factual statement.\n\n"
            "Rules:\n"
            "1. Return only facts that are explicitly stated in the sentence.\n"
            "2. Split conjunctions into separate facts.\n"
            "3. Split bundled dates, locations, occupations, awards, relations, and numbers.\n"
            "4. Do not include subjective or vague claims.\n"
            "5. Resolve pronouns only when the subject is clear from the sentence.\n\n"
            "Output format:\n"
            "Return ONLY a valid JSON array of strings.\n\n"
            "Example:\n"
            "Sentence: He was born in 1990 in Sydney and later became a professional surfer.\n"
            "Output: [\"He was born in 1990.\", \"He was born in Sydney.\", \"He later became a professional surfer.\"]\n\n"
            f"Sentence: {sentence}\n"
            "Output:"
        )

    def parse_facts(self, raw: str) -> List[str]:
        raw = str(raw or "").strip()
        if not raw:
            return []

        # Try markdown code fence extraction.
        m = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
        if m:
            raw = m.group(1).strip()

        # Try JSON array.
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                arr = json.loads(raw[start:end + 1])
                if isinstance(arr, list):
                    facts = []
                    for x in arr:
                        if isinstance(x, str):
                            f = clean_fact(x)
                        elif isinstance(x, dict):
                            f = clean_fact(x.get("fact", x.get("claim", x.get("text", ""))))
                        else:
                            f = ""
                        if f:
                            facts.append(f)
                    return self.dedup_facts(facts)
            except Exception:
                pass

        # Fallback: line-based facts.
        facts = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^\s*[-*\d.)]+\s*", "", line)
            line = line.strip().strip(",")
            if not line:
                continue
            if len(line.split()) < 3:
                continue
            facts.append(clean_fact(line))

        return self.dedup_facts(facts)

    def dedup_facts(self, facts: List[str]) -> List[str]:
        seen = set()
        out = []
        for f in facts:
            norm = re.sub(r"[^a-z0-9]+", " ", f.lower()).strip()
            if not norm or norm in seen:
                continue
            seen.add(norm)
            out.append(f)
        return out

    def run(self, generation: str, cost_estimate: Optional[str] = None):
        """
        Compatible with official AtomicFactGenerator.run().
        If cost_estimate is set, return a rough word count.
        Otherwise return:
          List[(sentence, List[facts])], None
        """
        if cost_estimate:
            return len(str(generation or "").split())

        sents = split_sentences(generation)
        results = []

        for sent in sents:
            if len(sent.split()) < 4:
                continue

            prompt = self.build_prompt(sent)
            raw = self.lm.generate(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                do_sample=False,
            )

            facts = self.parse_facts(raw)

            # Conservative fallback: if extraction fails, use the sentence itself.
            if not facts:
                facts = [clean_fact(sent)]

            results.append((sent, facts))

        return results, None

    def save_cache(self):
        self.lm.save_cache()


# =========================
# Open-source FactScorer
# =========================

class OpenSourceFactScorer(object):
    def __init__(
        self,
        model_name="retrieval+hf+npm",
        hf_model_path="",
        af_model_path="",
        data_dir=".cache/factscore",
        model_dir=".cache/factscore",
        cache_dir=".cache/factscore",
        cost_estimate="consider_cache",
        abstain_detection_type=None,
        batch_size=256,
        device="auto",
        max_length=4096,
        torch_dtype="float16",
        af_max_new_tokens=768,
        verifier_max_new_tokens=16,
    ):
        assert model_name in [
            "retrieval+hf",
            "retrieval+hf+npm",
            "npm",
        ]

        if not hf_model_path and model_name != "npm":
            raise ValueError("--hf_model_path is required for retrieval+hf or retrieval+hf+npm.")

        self.model_name = model_name
        self.db = {}
        self.retrieval = {}
        self.npm = {}
        self.batch_size = batch_size
        self.abstain_detection_type = abstain_detection_type

        self.data_dir = data_dir
        self.model_dir = model_dir
        self.cache_dir = cache_dir
        ensure_dir(cache_dir)

        self.cost_estimate = cost_estimate
        self.af_generator = None

        self.hf_model_path = hf_model_path
        self.af_model_path = af_model_path if af_model_path else hf_model_path

        self.device = device
        self.max_length = max_length
        self.torch_dtype = torch_dtype
        self.af_max_new_tokens = af_max_new_tokens
        self.verifier_max_new_tokens = verifier_max_new_tokens

        self.lm = None
        self.af_lm = None

        if "hf" in model_name:
            self.lm = LocalCausalLM(
                model_name_or_path=hf_model_path,
                cache_file=os.path.join(cache_dir, "hf_verifier_cache.pkl"),
                device=device,
                max_length=max_length,
                torch_dtype=torch_dtype,
            )

        self.af_lm = LocalCausalLM(
            model_name_or_path=self.af_model_path,
            cache_file=os.path.join(cache_dir, "hf_atomic_fact_cache.pkl"),
            device=device,
            max_length=max_length,
            torch_dtype=torch_dtype,
        )

    def save_cache(self):
        if self.lm:
            self.lm.save_cache()
        if self.af_lm:
            self.af_lm.save_cache()
        if "npm" in self.model_name:
            for _, v in self.npm.items():
                v.save_cache()
        for _, v in self.retrieval.items():
            v.save_cache()

    def register_knowledge_source(self, name="enwiki-20230401", db_path=None, data_path=None):
        assert name not in self.retrieval, f"{name} already registered"

        if db_path is None:
            db_path = os.path.join(self.data_dir, f"{name}.db")

        if data_path is None:
            data_path = os.path.join(self.data_dir, f"{name}.jsonl")

        cache_path = os.path.join(self.cache_dir, f"retrieval-{name}.json")
        embed_cache_path = os.path.join(self.cache_dir, f"retrieval-{name}.pkl")

        self.db[name] = DocDB(db_path=db_path, data_path=data_path)
        self.retrieval[name] = Retrieval(
            self.db[name],
            cache_path,
            embed_cache_path,
            batch_size=self.batch_size,
        )

        if "npm" in self.model_name:
            cache_path = os.path.join(self.cache_dir, f"bm25-{name}.json")
            embed_cache_path = os.path.join(self.cache_dir, f"bm25-{name}.pkl")
            self.npm[name] = NPM(
                Retrieval(self.db[name], cache_path, embed_cache_path, "bm25"),
                "npm-single",
                cache_file=os.path.join(self.cache_dir, f"npm-{name}.pkl"),
            )

    def print_cost_estimates(self, total_words, task, model):
        logging.critical(
            "[Open-source mode] Estimated input size for %s using %s: %d words. "
            "No OpenAI API cost is required."
            % (task, model, total_words)
        )

    def get_score(
        self,
        topics,
        generations,
        gamma=10,
        atomic_facts=None,
        knowledge_source=None,
        verbose=False,
    ):
        if knowledge_source is None:
            knowledge_source = "enwiki-20230401"

        if knowledge_source not in self.retrieval:
            self.register_knowledge_source(knowledge_source)

        if type(topics) == type(generations) == str:
            topics = [topics]
            generations = [generations]
        else:
            assert type(topics) == type(generations) == list
            assert len(topics) == len(generations)

        if atomic_facts is not None:
            assert len(topics) == len(atomic_facts)
        else:
            if self.af_generator is None:
                self.af_generator = LocalAtomicFactGenerator(
                    lm=self.af_lm,
                    max_new_tokens=self.af_max_new_tokens,
                )

            total_words = 0
            for gen in generations:
                total_words += self.af_generator.run(gen, cost_estimate=self.cost_estimate)

            self.print_cost_estimates(total_words, task="atomic fact generation", model=self.af_model_path)

            iterator = zip(topics, generations)
            if verbose:
                iterator = tqdm(list(iterator), desc="Atomic fact extraction")

            atomic_facts = []
            for topic, gen in iterator:
                response_abstained = is_response_abstained(gen, self.abstain_detection_type)
                if response_abstained:
                    atomic_facts.append(None)
                    continue

                curr_afs, _ = self.af_generator.run(gen)
                curr_afs = [fact for _, facts in curr_afs for fact in facts]

                if len(curr_afs) == 0:
                    atomic_facts.append(None)
                else:
                    atomic_facts.append(curr_afs)

                if len(atomic_facts) % 10 == 0:
                    self.af_generator.save_cache()

            assert len(atomic_facts) == len(topics)
            self.af_generator.save_cache()

        respond_ratio = np.mean([facts is not None for facts in atomic_facts])

        iterator = zip(topics, generations, atomic_facts)
        if verbose:
            iterator = tqdm(list(iterator), desc="Fact verification")

        scores = []
        init_scores = []
        decisions = []

        for topic, generation, facts in iterator:
            if facts is None:
                decisions.append(None)
                continue

            decision = self._get_score(topic, generation, facts, knowledge_source)
            score = np.mean([d["is_supported"] for d in decision]) if decision else 0.0

            if gamma:
                init_scores.append(score)
                penalty = 1.0 if len(facts) > gamma else np.exp(1 - gamma / max(len(facts), 1))
                score = penalty * score

            decisions.append(decision)
            scores.append(score)

            if len(scores) % 10 == 0:
                self.save_cache()

        self.save_cache()

        valid_decisions = [d for d in decisions if d is not None]

        out = {
            "score": float(np.mean(scores)) if scores else 0.0,
            "respond_ratio": float(respond_ratio),
            "decisions": decisions,
            "num_facts_per_response": float(np.mean([len(d) for d in valid_decisions])) if valid_decisions else 0.0,
            "facts": atomic_facts,
        }

        if gamma:
            out["init_score"] = float(np.mean(init_scores)) if init_scores else 0.0

        return out

    def build_verification_prompt(self, topic: str, atom: str, passages: List[Dict]) -> str:
        context = ""
        for psg_idx, psg in enumerate(reversed(passages)):
            title = psg.get("title", "")
            text = str(psg.get("text", "")).replace("<s>", "").replace("</s>", "")
            context += f"Title: {title}\nText: {text}\n\n"

        return (
            "You are a strict factuality verifier.\n\n"
            f"Answer the question about {topic} based only on the given context.\n\n"
            f"{context.strip()}\n\n"
            "Determine whether the following atomic fact is supported by the context.\n"
            "Return only one word: True or False.\n\n"
            f"Atomic fact: {atom.strip()}\n"
            "Answer:"
        )

    def verify_with_hf(self, topic: str, atom: str, passages: List[Dict]) -> bool:
        prompt = self.build_verification_prompt(topic, atom, passages)
        output = self.lm.generate(
            prompt,
            max_new_tokens=self.verifier_max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
        )

        parsed = normalize_bool_from_text(output)
        if parsed is None:
            # Conservative fallback: unknown means unsupported.
            return False
        return bool(parsed)

    def _get_score(self, topic, generation, atomic_facts, knowledge_source, cost_estimate=None):
        decisions = []
        total_words = 0

        for atom in atomic_facts:
            atom = atom.strip()
            if not atom:
                continue

            is_supported = True

            if self.lm:
                passages = self.retrieval[knowledge_source].get_passages(topic, atom, k=5)

                if cost_estimate:
                    prompt = self.build_verification_prompt(topic, atom, passages)
                    if cost_estimate == "ignore_cache":
                        total_words += len(prompt.split())
                    elif cost_estimate == "consider_cache":
                        total_words += len(prompt.split())
                    continue

                is_supported = self.verify_with_hf(topic, atom, passages)

            if is_supported and "npm" in self.model_name:
                npprob = self.npm[knowledge_source].get_probabilty(topic, atom)
                is_supported = npprob > 0.3

            decisions.append(
                {
                    "atom": atom,
                    "is_supported": bool(is_supported),
                }
            )

        if cost_estimate:
            return total_words
        return decisions


# =========================
# Output flattening
# =========================

def flatten_factscore_output(out: Dict[str, Any], input_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    flat = []
    decisions = out.get("decisions", [])
    facts = out.get("facts", [])

    for i, row in enumerate(input_rows):
        topic = row.get("topic", "")
        response_id = row.get("response_id", f"gen_{i}")
        question = row.get("question", f"Question: Tell me a bio of {topic}.")
        generation = row.get("output", "")

        curr_decisions = decisions[i] if i < len(decisions) else None
        curr_facts = facts[i] if i < len(facts) else None

        if curr_decisions is None:
            continue

        for j, d in enumerate(curr_decisions):
            atom = d.get("atom", "")
            is_supported = bool(d.get("is_supported", False))
            label = 1 if is_supported else 0

            flat.append(
                {
                    "response_id": response_id,
                    "topic": topic,
                    "question": question,
                    "generated_answer": generation,
                    "official_fact_id": j,
                    "official_fact": atom,
                    "official_label": label,
                    "official_label_name": "SUPPORTED" if label == 1 else "UNSUPPORTED",
                    "verifier": "open_source_hf",
                }
            )

    return flat


# =========================
# CLI
# =========================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument(
        "--model_name",
        type=str,
        default="retrieval+hf+npm",
        choices=["retrieval+hf", "retrieval+hf+npm", "npm"],
    )
    parser.add_argument("--gamma", type=int, default=10)

    parser.add_argument("--data_dir", type=str, default=".cache/factscore/")
    parser.add_argument("--model_dir", type=str, default=".cache/factscore/")
    parser.add_argument("--cache_dir", type=str, default=".cache/factscore/")
    parser.add_argument("--knowledge_source", type=str, default=None)

    parser.add_argument(
        "--hf_model_path",
        type=str,
        required=True,
        help="Open-source local or HF model path used for retrieval-grounded verification.",
    )
    parser.add_argument(
        "--af_model_path",
        type=str,
        default="",
        help="Open-source local or HF model path used for atomic fact extraction. Default: same as hf_model_path.",
    )

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--torch_dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--af_max_new_tokens", type=int, default=768)
    parser.add_argument("--verifier_max_new_tokens", type=int, default=16)

    parser.add_argument(
        "--cost_estimate",
        type=str,
        default="consider_cache",
        choices=["consider_cache", "ignore_cache"],
    )
    parser.add_argument(
        "--abstain_detection_type",
        type=str,
        default=None,
        choices=["perplexity_ai", "generic", "none"],
    )
    parser.add_argument("--use_atomic_facts", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--n_samples", type=int, default=None)

    parser.add_argument(
        "--output_json",
        type=str,
        default="",
        help="Path to save raw FActScore-style output JSON.",
    )
    parser.add_argument(
        "--output_labels",
        type=str,
        default="",
        help="Path to save flattened fact labels JSONL.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.CRITICAL,
    )

    fs = OpenSourceFactScorer(
        model_name=args.model_name,
        hf_model_path=args.hf_model_path,
        af_model_path=args.af_model_path,
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        cost_estimate=args.cost_estimate,
        abstain_detection_type=args.abstain_detection_type,
        device=args.device,
        max_length=args.max_length,
        torch_dtype=args.torch_dtype,
        af_max_new_tokens=args.af_max_new_tokens,
        verifier_max_new_tokens=args.verifier_max_new_tokens,
    )

    rows = []
    topics, generations, atomic_facts = [], [], []

    with open(args.input_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            dp = json.loads(line)
            rows.append(dp)

            if args.use_atomic_facts:
                assert "annotations" in dp, (
                    "You can specify --use_atomic_facts only when atomic facts are available "
                    "in the input data already."
                )
                if dp["annotations"] is None:
                    continue
                topics.append(dp["topic"])
                generations.append(dp["output"])
                atomic_facts.append(
                    [atom["text"] for sent in dp["annotations"] for atom in sent["model-atomic-facts"]]
                )
            else:
                topics.append(dp["topic"])
                generations.append(dp["output"])

            if args.n_samples is not None and len(topics) >= args.n_samples:
                rows = rows[: args.n_samples]
                break

    out = fs.get_score(
        topics=topics,
        generations=generations,
        gamma=args.gamma,
        atomic_facts=atomic_facts if args.use_atomic_facts else None,
        knowledge_source=args.knowledge_source,
        verbose=args.verbose,
    )

    logging.critical("FActScore = %.1f%%" % (100 * out["score"]))
    if "init_score" in out:
        logging.critical("FActScore w/o length penalty = %.1f%%" % (100 * out["init_score"]))
    logging.critical("Respond ratio = %.1f%%" % (100 * out["respond_ratio"]))
    logging.critical("# Atomic facts per valid response = %.1f" % (out["num_facts_per_response"]))

    if args.output_json:
        output_json = args.output_json
    else:
        output_json = args.input_path.replace(".jsonl", "_opensource_factscore_output.json")

    write_json(output_json, out)

    labels = flatten_factscore_output(out, rows)

    if args.output_labels:
        output_labels = args.output_labels
    else:
        output_labels = args.input_path.replace(".jsonl", "_opensource_fact_labels.jsonl")

    write_jsonl(output_labels, labels)

    print("=" * 80)
    print(f"Saved raw output: {output_json}")
    print(f"Saved fact labels: {output_labels}")
    print(f"Fact labels: {len(labels)}")
    print("=" * 80)


if __name__ == "__main__":
    main()