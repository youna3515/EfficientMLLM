import os
from openai import OpenAI
# 'openai.errors'가 아닌 'openai'에서 직접 에러 클래스를 가져옵니다
from openai import AuthenticationError, APIConnectionError, RateLimitError 

## api key가 유효한지 테스트 하는 코드입니다 ##

# ⬇️ --- 여기에 OpenRouter API 키를 붙여넣으세요 --- ⬇️
OPENROUTER_API_KEY = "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" 
# ⬆️ --- 여기에 OpenRouter API 키를 붙여넣으세요 --- ⬆️

# OpenRouter 설정
BASE_URL = "https://openrouter.ai/api/v1"
# 사용할 모델 (요청하신 모델)
MODEL = "qwen/qwen2.5-vl-32b-instruct:free"

# API 키가 입력되었는지 기본 확인
if OPENROUTER_API_KEY == "sk-or-v1-##" or OPENROUTER_API_KEY == "":
    print("❌ 에러: 스크립트의 'OPENROUTER_API_KEY' 변수에 실제 키를 입력해주세요.")
    exit()

print("API 키 및 모델 응답 테스트를 시작합니다...")
print(f"Base URL: {BASE_URL}")
print(f"Model: {MODEL}")

try:
    # 1. 클라이언트 초기화
    client = OpenAI(
        base_url=BASE_URL,
        api_key=OPENROUTER_API_KEY,
        timeout=20, # 응답 생성을 위해 타임아웃을 20초로 늘림
    )

    # 2. '모델 목록' 대신 실제 '채팅 완료' 요청 보내기
    print("\n모델에 쿼리를 전송 중입니다...")
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "hello what is your name?"
            }
        ],
        max_tokens=50 # 간단한 답변을 받기에 충분
    )
    
    # 3. 성공
    print("\n✅ [성공] API 키가 유효하며, 모델이 응답했습니다!")
    print("--- 모델 응답 ---")
    print(completion.choices[0].message.content)
    print("-----------------")

except AuthenticationError as e:
    # 4. 실패 (인증 오류)
    print("\n❌ [실패] API 키가 유효하지 않습니다.")
    print("--- 에러 상세 정보 ---")
    print(e)
    print("--------------------")
    print("OpenRouter 대시보드에서 API 키가 올바른지, 활성화되어 있는지 확인하세요.")

except RateLimitError as e:
    # 5. 실패 (요청 횟수 제한)
    print("\n❌ [실패] API 요청 횟수 제한(Rate Limit)에 걸렸습니다.")
    print("--- 에러 상세 정보 ---")
    print(e)
    print("--------------------")
    print("잠시 후 다시 시도해보세요.")

except APIConnectionError as e:
    # 6. 실패 (연결 오류)
    print(f"\n❌ [실패] API 서버에 연결할 수 없습니다.")
    print(f"Base URL ({BASE_URL})이 올바른지, 네트워크 연결 상태를 확인하세요.")
    print("--- 에러 상세 정보 ---")
    print(e)
    print("--------------------")
    
except Exception as e:
    # 7. 실패 (기타 오류)
    # (예: 모델이 존재하지 않거나, OpenRouter가 해당 모델을 제공 중단한 경우)
    print(f"\n❌ [실패] 알 수 없는 에러가 발생했습니다.")
    print("--- 에러 상세 정보 ---")
    print(e)
    print("--------------------")