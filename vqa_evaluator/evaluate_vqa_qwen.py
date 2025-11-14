import os
import base64
import json
import re
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from openai import OpenAI, RateLimitError, APIError
from tqdm import tqdm # 👈 올바른 위치의 import
import datetime  # 👈 날짜/시간 사용을 위해 임포트

#--- 테스트 할 카테고리(폴더) 입력 ---
CATEGORIES_TO_RUN = [
    # "artwork",
    # "celebrity",
    # "code_reasoning"
    # "commonsense_reasoning"
    # "landmark",
    # "numerical_calculation",
    # "posters",
    # "scene",
    "text_translation",
]

# --- 1. 설정 (OpenAI API용으로 수정) ---
OPENAI_API_KEY = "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" # 👈 OpenAI API 키 입력
MODEL = "gpt-4o"  # 👈 최신 VLM 모델 'gpt-4o'
MAX_RETRIES = 10
BASE_DATA_DIR = Path("/nas3/EfficientMLLM/data/MME_Benchmark")
RESULT_DIR = Path("vqa_evaluator/result")
EVALUATION_PROMPT = """
You are an evaluation assistant.

Your ONLY task is to rate an image-question pair along two dimensions:

1. Image Complexity
2. Query Globalness

You MUST follow the definitions and rules below EXACTLY.
Do NOT solve the question, do NOT answer it. Just rate the two dimensions.

=====================
1. GENERAL INSTRUCTIONS
=====================

- You are given:
  - one image
  - one question (from the MME benchmark).
- You must output exactly ONE JSON object with the following keys:
  - "complexity"            : integer in [0, 100]
  - "globalness"            : integer in [0, 100]
  - "complexity_rationale"  : short English text
  - "globalness_rationale"  : short English text
- IMPORTANT: The JSON object MUST start with the key "complexity_rationale".
  Example of correct key order:
  {
    "complexity_rationale": "...",
    "globalness_rationale": "...",
    "complexity": 50,
    "globalness": 70
  }
- Use INTEGERS ONLY for "complexity" and "globalness", no decimals.
- Use the full 0-100 range where appropriate (do not cluster everything in the middle).
- Base your judgment ONLY on the provided image and question.
- You are NOT judging how hard this is for an LLM.
  You are judging properties of the IMAGE and the QUESTION.

At the very end of your response, output ONLY the JSON object.
No extra text, no comments, no markdown code fences.

=====================
2. IMAGE COMPLEXITY (0-100)
=====================

“Image Complexity” measures how visually dense and rich the scene is:
how many objects, how much background detail, texture, clutter, and spatial layering.

Use this scale as a guideline (examples are illustrative, not exhaustive):

- 0-10: Minimal
  - Single very simple object or symbol.
  - Plain or uniform background.
  - Almost no texture or depth.
  - Example: A black icon on a white background.

- 11-25: Simple
  - One main object with a very simple background.
  - Few or no other objects.
  - Limited texture, almost no occlusion.
  - Example: A single mug on a plain table with empty background.

- 26-40: Basic Scene
  - One or a few objects in a basic environment.
  - Some meaningful background but still clean.
  - Limited depth or layering.
  - Example: A person standing in front of a wall, a sign on a pole with some sky.

- 41-60: Moderately Complex
  - Several objects or visual elements that matter.
  - Background has meaningful details, but main subject still clear.
  - Some depth, textures, or partial occlusions.
  - Example: A desk with laptop, books, and a cup, plus visible room background.

- 61-80: Complex Scene
  - Many objects or regions could be relevant.
  - Rich background and foreground with multiple interactions or relationships.
  - Clear sense of depth and spatial structure; noticeable clutter or overlapping.
  - Example: A street scene with cars, pedestrians, shops, and signs.

- 81-100: Highly Complex / Chaotic
  - Dense scene with many overlapping objects.
  - Heavy textures, crowd, many text regions, or strong visual “noise”.
  - It takes effort to visually parse all elements.
  - Example: A festival or market at night with many people, signs, lights, and objects.

Guidelines:
- Almost empty scene → near 0-15.
- Average photo with several objects → often 30-60.
- Cluttered or very busy real-world scene → often 60-90.
- Reserve 95-100 for extremely dense or chaotic scenes.

=====================
3. QUERY GLOBALNESS (0-100)
=====================

“Query Globalness” measures HOW MUCH of the image and WHAT LEVEL of information
the question depends on:

- Very local / pixel-level → low score.
- Whole-scene / high-level understanding → high score.

Use this scale:

- 0-10: Pixel-Level / Ultra-Local
  - Depends on an extremely tiny region (almost a single point).
  - Very raw low-level detail (e.g., exact pixel value).

- 11-25: Micro-Region / Fine Feature
  - Depends on a small local texture or minor detail on an object.
  - Example: “Is there a small scratch here?”

- 26-40: Object or Symbol Focused (Local)
  - Focused on a single object or a small text/icon region.
  - Answerable by looking at ONE localized region, not the whole scene.
  - Examples:
    - “What color is the man's tie?”
    - “What is the number on the door?”
    - “Is there a Wi-Fi icon on the screen?”

- 41-60: Local Interaction / Nearby Relationships
  - Depends on relations between a few nearby objects or a local sub-region.
  - Still not truly global, but more than a single isolated object.
  - Examples:
    - “What is the person holding?”
    - “Is the dog sitting on the couch or on the floor?”
    - “How many red cars are there in the front area?”

- 61-80: Main Subject or Central Scene Understanding (Semi-Global)
  - Requires understanding the main subject or central activity.
  - Uses a large portion of the image, but not every corner.
  - Examples:
    - “What sport is being played?”
    - “What is the main person doing?”
    - “Is this place a beer garden?”

- 81-100: Global Interpretation / Full-Scene Narrative
  - Requires reasoning about the entire scene: environment, context, event, or story.
  - Often needs integrating clues from many regions.
  - Examples:
    - “What is happening overall in this scene?”
    - “What kind of place is this (classroom, factory, market, etc.)?”
    - “What is the general mood or theme of this photo?”

Edge cases:
- Simple image but global question:
  - Complexity can be low, globalness can be high.
- Complex image but very local question:
  - Complexity can be high, globalness can be low.
- If unsure, choose a middle value that best matches the descriptions (e.g., 45-55).

=====================
4. OUTPUT FORMAT (MANDATORY)
=====================

After analyzing the image and the question, output EXACTLY one JSON object,
with keys in THIS order:

{
  "complexity_rationale": "<short explanation in English>",
  "globalness_rationale": "<short explanation in English>",
  "complexity": <INTEGER BETWEEN 0 AND 100>,
  "globalness": <INTEGER BETWEEN 0 AND 100>
}

No extra keys.
No extra text before or after the JSON.
No markdown code fences.
"""

# --- 3. OpenAI 클라이언트 설정 ---
client = OpenAI(
    api_key=OPENAI_API_KEY,
)

# --- 2. 함수들 ---
def encode_image_to_base64(image_path):
    """로컬 이미지 파일을 Base64 문자열로 인코딩"""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except IOError as e:
        print(f"Error reading image {image_path}: {e}")
        return None

def parse_scores_from_response(response_text):
    """
    VLM 응답 텍스트에서 JSON을 추출하고 점수와 Rationale을 파싱
    """
    try:
        match = re.search(r"\{\s*\"complexity_rationale\".*?\}", response_text, re.DOTALL) 
        if match:
            json_str = match.group(0)
            data = json.loads(json_str)
            
            complexity = int(data['complexity'])
            globalness = int(data['globalness'])
            comp_rationale = str(data['complexity_rationale'])
            glob_rationale = str(data['globalness_rationale'])
            
            return complexity, globalness, comp_rationale, glob_rationale
        else:
            print(f"Warning: No JSON found in response: {response_text}")
            return None, None, None, None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        print(f"Error parsing JSON response: {e}\nResponse was: {response_text}")
        return None, None, None, None

def get_vlm_evaluation(image_path, query_text):
    """
    주어진 이미지와 쿼리로 VLM API를 호출하고 점수와 Rationale을 반환
    """
    
    base64_image = encode_image_to_base64(image_path)
    if base64_image is None:
        # 🚨 [수정] 4개의 None 반환
        return None, None, None, None
        
    image_url = f"data:image/jpeg;base64,{base64_image}"

    system_message = {
        "role": "system",
        "content": EVALUATION_PROMPT
    }
    
    user_prompt_text = f""" **The Query:** {query_text} """ 
    user_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": user_prompt_text},
            {"type": "image_url", "image_url": {"url": image_url}}
        ]
    }
    
    # 3. API 호출 (재시도 로직 포함)
    for attempt in range(MAX_RETRIES):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=[system_message, user_message],
                # max_tokens=200, 
                # temperature=0.4
            )

            if not getattr(completion, "choices", None) or len(completion.choices) == 0:
                print(f"Warning: completion.choices is empty: {completion}")
                continue 

            response_content = completion.choices[0].message.content
            
            # 4. 응답 파싱
            complexity, globalness, comp_rationale, glob_rationale = parse_scores_from_response(response_content)
            print("image_path: ", image_path, "complexity: ", complexity, "globalness: ", globalness) 
            
            if complexity is not None:
                return complexity, globalness, comp_rationale, glob_rationale # 성공
            else:
                print(f"Failed to parse (attempt {attempt+1}): {response_content}")
                print("Retrying in 10s...")
                time.sleep(10) 

        except RateLimitError as e:
            wait = 10
            print(f"[{attempt+1}/{MAX_RETRIES}] Rate limit hit — retrying in {wait}s")
            time.sleep(wait)

        except APIError as e:
            print(f"API error: {e}")
            break 
        
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            print("Retrying in 60s...")
            time.sleep(60)

    print(f"Failed to get evaluation for {image_path.name} after {MAX_RETRIES} attempts.")
    return None, None, None, None # 모든 재시도 실패

# --- 3. 메인 실행 로직 ---

def main():
    all_results = []
    
    # 결과 저장 폴더 생성
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    for category in CATEGORIES_TO_RUN:
        category_dir = BASE_DATA_DIR / category
        print(f"\n--- Processing Category: {category} ---")
        
        if not category_dir.is_dir():
            print(f"Warning: Directory not found, skipping: {category_dir}")
            continue

        image_files = sorted(list(category_dir.glob("*.png")))
        
        if not image_files:
            print(f"Warning: No .png files found in {category_dir}")
            continue
            
        for image_path in tqdm(image_files, desc=f"Evaluating {category}"):
            file_id = image_path.stem
            text_path = category_dir / f"{file_id}.txt"
            
            if not text_path.exists():
                print(f"Warning: Missing text file for {image_path.name}, skipping.")
                continue

            try:
                with open(text_path, 'r', encoding='utf-8') as f:
                    query_text = f.read().strip()
            except Exception as e:
                print(f"Error reading text file {text_path}: {e}, skipping.")
                continue
                
            complexity, globalness, comp_rationale, glob_rationale = get_vlm_evaluation(image_path, query_text)
            
            if complexity is not None:
                all_results.append({
                    "category": category,
                    "id": file_id,
                    "image_path": str(image_path),
                    "complexity": complexity,
                    "globalness": globalness,
                    "complexity_rationale": comp_rationale,
                    "globalness_rationale": glob_rationale
                })

    if not all_results:
        print("\nNo results were collected. Exiting.")
        return

    df = pd.DataFrame(all_results)
    df['complexity'] = pd.to_numeric(df['complexity'])
    df['globalness'] = pd.to_numeric(df['globalness'])
    df = df.dropna() 
    
    # --- 터미널 출력 (Rationale 제외, 정수만) ---
    print("\n--- Individual Scores by Image Path ---")
    columns_to_print = ['image_path', 'category', 'complexity', 'globalness']
    print(df[columns_to_print].to_string(index=False)) 
    
    print("---------------------------------------")
    print("\n--- Evaluation Complete ---")
    print(f"Total items evaluated: {len(df)}")

    print("\n--- Average Scores by Category ---")
    avg_scores = df.groupby('category')[['complexity', 'globalness']].mean()
    print(avg_scores.to_string(float_format="%.2f")) # 평균은 소수점 2자리 유지
    print("---------------------------------")

    # --- Plot 및 Rationale 파일 저장 ---
    
    # 1. 파일명 구성 요소 생성
    timestamp_str = datetime.datetime.now().strftime('%y%m%d_%H%M') 
    categories_str = "_".join(CATEGORIES_TO_RUN) # 예: test
    
    # 2. 기본 파일 이름 (예: 251112_2015_test_gpt-4o)
    base_filename = f"{timestamp_str}_{categories_str}_{MODEL}"
    
    # 3. 중복 확인 및 최종 저장 경로 결정
    plot_path = RESULT_DIR / f"{base_filename}.png"
    counter = 2
    
    while plot_path.exists():
        plot_path = RESULT_DIR / f"{base_filename}_{counter}.png"
        counter += 1
        
    # 4. Rationale JSON 파일 저장
    # 플롯 경로에서 확장자만 .txt로 변경 (예: .../251112_2015_test_gpt-4o.txt)
    rationale_txt_path = plot_path.with_suffix('.txt')
    try:
        with open(rationale_txt_path, 'w', encoding='utf-8') as f:
            # all_results 리스트 전체를 JSON으로 저장
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\nRationale JSON saved to {rationale_txt_path}")
    except Exception as e:
        print(f"\nError saving rationale JSON: {e}")

    # 5. 플롯 생성 및 저장
    print("Generating plot...")
    plt.figure(figsize=(12, 8))
    
    ax = sns.scatterplot(
        data=df,
        x='complexity',
        y='globalness',
        hue='category',
        palette='deep',
        s=100,
        alpha=0.7
    )
    
    ax.set_title(f'MME Benchmark: Image Complexity vs. Globalness (Model: {MODEL})', fontsize=16)
    
    # (X/Y 축 레이블, 틱, 범위는 0-100 정수 기준으로 유지)
    ax.set_xlabel('Image Complexity (0-100)', fontsize=12)
    ax.set_ylabel('Image and Query Globalness (0-100)', fontsize=12) 
    ticks = range(0, 101, 20) # 0, 20, 40, 60, 80, 100
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlim(-5, 105) 
    ax.set_ylim(-5, 105) 
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(title='Category', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    
    plt.savefig(plot_path)
    print(f"Plot saved to {plot_path}")

# --- 4. 스크립트 실행 ---
if __name__ == "__main__":
    try:
        import pandas
        import matplotlib
        import seaborn
        import openai
    except ImportError as e:
        print(f"Error: Missing required library: {e.name}")
        print("Please install the required libraries using:")
        print("pip install pandas matplotlib seaborn openai tqdm")
        exit(1)
        
    main()