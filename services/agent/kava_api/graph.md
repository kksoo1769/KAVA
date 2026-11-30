```mermaid
flowchart TD
    START(["사용자 요청"]) --> ROUTER{"router<br/>이미지 유무와 종류 판별"}

    %% 텍스트 경로
    ROUTER -->|"이미지 없음"| TEXT["text<br/>도구 정의를 주고 첫 응답을 본다<br/>도구를 안 부르면 일반 형식으로 다시 답한다"]
    TEXT --> TEXT_CONDITION{"도구 호출?"}
    TEXT_CONDITION -->|"아니요"| END(["최종 응답"])
    TEXT_CONDITION -->|"예"| TEXT_TOOLS["text_tools<br/>계산, 날짜, 통계, 글자 수, 단위, 검색"]
    TEXT_TOOLS --> TEXT

    %% 이미지 경로
    ROUTER -->|"사진, 차트<br/>또는 OCR 글자가 이미 있는 문서, 표"| IMAGE["image<br/>KLaVA-2가 이미지를 보고 답한다<br/>차트는 차트 영역만 잘라 넣는다"]
    ROUTER -->|"문서, 표<br/>OCR 필요"| OCR_DOC["ocr_doc<br/>일반 문서 인식"]
    ROUTER -->|"병렬 실행"| OCR_ACC["ocr_num_acc<br/>숫자 정밀 인식"]
    ROUTER -->|"병렬 실행"| OCR_FAST["ocr_num_fast<br/>숫자 빠른 인식"]
    OCR_DOC --> OCR_MERGE["ocr_merge<br/>세 OCR 결과 병합"]
    OCR_ACC --> OCR_MERGE
    OCR_FAST --> OCR_MERGE
    OCR_MERGE -->|"질문에 OCR 글자를 붙인다"| IMAGE
    IMAGE --> IMAGE_CONDITION{"도구 호출?"}
    IMAGE_CONDITION -->|"아니요"| END
    IMAGE_CONDITION -->|"예"| IMAGE_TOOLS["image_tools<br/>zoom_in, 계산, 검색"]
    IMAGE_TOOLS -->|"확대본을 결과에 붙인다"| IMAGE
```
