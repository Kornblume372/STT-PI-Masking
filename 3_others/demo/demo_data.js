// Demo data: three customer utterances from the AI Hub counselling speech dataset (NIA), transcribed by Transcribe 2.
// baseline = the baseline rule R1, filter = mask_transcript(version="slides"); leaks = personal data left readable.
window.DEMO_DATA = {
 "source": "aihub",
 "engine": "transcribe2",
 "utterances": [
  {
   "speaker": "Customer",
   "text": "네, 제 취소를 좀 빠르게 해주셨으면 좋겠어요. 제 이름은 김 모두이고 생년월일은 59년 1월 23일입니다.",
   "duration": 5.739,
   "audio": "audio/clip1.wav",
   "pii": [
    {
     "s": 33,
     "e": 37,
     "type": "고객 이름"
    },
    {
     "s": 46,
     "e": 56,
     "type": "생년월일"
    }
   ],
   "baseline": {
    "masks": [
     {
      "s": 46,
      "e": 56,
      "tag": "number pattern"
     }
    ],
    "leaks": [
     {
      "s": 33,
      "e": 37,
      "type": "고객 이름"
     }
    ]
   },
   "filter": {
    "masks": [
     {
      "s": 33,
      "e": 37,
      "tag": "NER model"
     },
     {
      "s": 46,
      "e": 56,
      "tag": "number pattern"
     }
    ],
    "leaks": []
   }
  },
  {
   "speaker": "Customer",
   "text": "병합에는 02-123-4567로 되어 있어요. 맞습니까?",
   "duration": 3.744,
   "audio": "audio/clip2.wav",
   "pii": [
    {
     "s": 5,
     "e": 16,
     "type": "전화번호"
    }
   ],
   "baseline": {
    "masks": [
     {
      "s": 5,
      "e": 16,
      "tag": "number pattern"
     }
    ],
    "leaks": []
   },
   "filter": {
    "masks": [
     {
      "s": 5,
      "e": 16,
      "tag": "number pattern"
     }
    ],
    "leaks": []
   }
  },
  {
   "speaker": "Customer",
   "text": "공이 다시 일 이 삼 다시 오 육 칠 팔 맞죠?",
   "duration": 2.213,
   "audio": "audio/clip3.wav",
   "pii": [
    {
     "s": 0,
     "e": 22,
     "type": "전화번호"
    }
   ],
   "baseline": {
    "masks": [],
    "leaks": [
     {
      "s": 0,
      "e": 22,
      "type": "전화번호"
     }
    ]
   },
   "filter": {
    "masks": [
     {
      "s": 0,
      "e": 22,
      "tag": "spoken digits"
     }
    ],
    "leaks": []
   }
  }
 ]
};
