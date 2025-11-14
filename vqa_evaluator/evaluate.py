# evaluate.py
import os
import json
from collections import defaultdict
import string

# -------------------------
# 1. 기본 설정g
# -------------------------

# 복잡도/글로벌니스 정보가 들어있는 JSON 경로
anno_base_path = "/nas3/damon/research/token_compression/others/vqa_evaluator/result"
anno_template = "251113_{task}_gpt-4o.txt"

# prediction 파일 경로
pred_base_path = "/nas3/damon/evaluation/eval/MME/answers_upload/pred_slot"
pred_template = "{task}.txt"

# 사용할 task들 (파일 이름의 {task}와 매칭)
tasks = [
    # "test"
    "OCR",
    "color",
    "existence",
    "position",
    "count",
    # "commonsense_reasoning",
]


# -------------------------
# 2. Annotation 로드 (id → (C, G) 매핑)
# -------------------------

id_to_region_info = {}  # image_id(str) -> (complexity, globalness)

for task in tasks:
    anno_path = os.path.join(anno_base_path, anno_template.format(task=task))
    if not os.path.exists(anno_path):
        print(f"[WARN] Annotation file not found: {anno_path} → 이 task는 스킵")
        continue

    with open(anno_path, "r") as f:
        data = json.load(f)

    for item in data:
        img_id = str(item.get("id"))  # 예: "000000494427"
        c = item.get("complexity", None)
        g = item.get("globalness", None)
        if c is None or g is None:
            continue

        id_to_region_info[img_id] = (c, g)

print(f"[INFO] Annotation에서 로드된 image id 수: {len(id_to_region_info)}")


# -------------------------
# 3. Region 분류 함수
# -------------------------

def get_region(complexity: float, globalness: float) -> str:
    """
    Region 정의:
      - Global: C <= 40  (G 조건 없음)
      - Local : C > 40 and G <= 40   (C=40은 Global로 포함)
      - Mixed : 그 외
    """
    if complexity <= 40:
        return "global"
    elif complexity > 40 and globalness <= 40:
        return "local"
    else:
        return "mixed"


# -------------------------
# 4. 정답 여부 판정 함수
# -------------------------

def is_correct_answer(gt: str, pred: str) -> bool:
    """
    MME 스타일 yes/no / 단답형을 가정하고,
    pred의 첫 단어를 정규화해서 GT와 비교.
    """
    gt_norm = gt.strip().lower().strip(string.punctuation)

    if len(pred.strip()) == 0:
        return False

    first_token = pred.strip().split()[0]
    pred_norm = first_token.lower().strip(string.punctuation)

    return gt_norm == pred_norm


# -------------------------
# 5. 카운트 구조 정의
# -------------------------

# region 기준
region_counts = {
    "global": {"correct": 0, "total": 0},
    "local": {"correct": 0, "total": 0},
    "mixed": {"correct": 0, "total": 0},
}

# task + region 기준
task_region_counts = defaultdict(
    lambda: {
        "global": {"correct": 0, "total": 0},
        "local": {"correct": 0, "total": 0},
        "mixed": {"correct": 0, "total": 0},
    }
)

# 🔹 Task별 전체 정확도 (region 무시)
task_overall_counts = {
    task: {"correct": 0, "total": 0} for task in tasks
}

missing_anno_count = 0


# -------------------------
# 6. Prediction 파일 읽어서 평가
# -------------------------

for task in tasks:
    pred_path = os.path.join(pred_base_path, pred_template.format(task=task))
    if not os.path.exists(pred_path):
        print(f"[WARN] Predict file not found: {pred_path} → 이 task는 스킵")
        continue

    print(f"[INFO] Processing prediction file: {pred_path}")

    with open(pred_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 예시:
            # 000000494427.txt\tQuestion text\tGT\tPred full sentence...
            parts = line.split("\t", 3)
            if len(parts) < 4:
                print(f"[WARN] Unexpected line format (skip): {line[:100]}")
                continue

            img_file, question, gt, pred = parts
            img_id = os.path.splitext(img_file)[0]  # "000000494427.txt" → "000000494427"

            if img_id not in id_to_region_info:
                missing_anno_count += 1
                continue

            c, g = id_to_region_info[img_id]
            region = get_region(c, g)

            correct = is_correct_answer(gt, pred)

            # 1) region 기준 카운트
            region_counts[region]["total"] += 1
            if correct:
                region_counts[region]["correct"] += 1

            # 2) task + region 기준 카운트
            task_region_counts[task][region]["total"] += 1
            if correct:
                task_region_counts[task][region]["correct"] += 1

            # 3) 🔹 task별 전체 카운트 (region 무시)
            task_overall_counts[task]["total"] += 1
            if correct:
                task_overall_counts[task]["correct"] += 1


# -------------------------
# 7. 결과 출력
# -------------------------

print("\n========================")
print(" 전체 Region 기준 정확도 ")
print("========================")
for region in ["global", "local", "mixed"]:
    total = region_counts[region]["total"]
    correct = region_counts[region]["correct"]
    acc = 0.0 if total == 0 else 100.0 * correct / total
    print(f"{region.capitalize():6s}: "
          f"{correct:5d} / {total:5d}  →  {acc:6.2f}%")

print("\n==============================")
print(" Task별 전체 정확도 (Region 무시)")
print("==============================")
for task in tasks:
    total = task_overall_counts[task]["total"]
    correct = task_overall_counts[task]["correct"]
    acc = 0.0 if total == 0 else 100.0 * correct / total
    print(f"{task:10s}: {correct:5d} / {total:5d}  →  {acc:6.2f}%")

print("\n====================================")
print(" Task + Region 별 정확도 (참고용) ")
print("====================================")
for task in tasks:
    print(f"\n[Task: {task}]")
    for region in ["global", "local", "mixed"]:
        total = task_region_counts[task][region]["total"]
        correct = task_region_counts[task][region]["correct"]
        acc = 0.0 if total == 0 else 100.0 * correct / total
        print(f"  {region.capitalize():6s}: "
              f"{correct:5d} / {total:5d}  →  {acc:6.2f}%")

print(f"\n[INFO] Annotation에 없는 image id로 인해 스킵된 항목 수: {missing_anno_count}")
