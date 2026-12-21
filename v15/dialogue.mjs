// One conversation per process, no prefabricated assistant turns.
export const system='你是我的行程助手。每次用一句简短的中文回答，尽量不超过25个字，不写计算过程。';
export const questions=[
 '周六我们三个人去苏州，预算共900元，每人能花多少？',
 '往返车票每人120元，买完还剩多少钱？',
 '三个人午餐一共花了180元，现在还剩多少？',
 '再买三张60元的门票呢？',
 '还够每人买一杯25元的咖啡吗？',
 '买完咖啡还剩多少钱？',
 '平摊到每个人呢？',
 '把咖啡换成每人10元的水，余额变成多少？',
 '提醒一下，原定哪天去哪里？',
 '用一句话总结人数、总预算和最后的余额。'
];

// A second workload with longer answers, references to earlier turns and
// mixed Chinese/English terms. Run separately from the ABBA comparison.
export const technical={
 system:'你是一位推理工程师。每次用一两句中文直接回答，约40个汉字。',
 questions:[
  '我想在 CPU 上跑大模型。Prefill 是做什么的？',
  '它跟 Decode 有什么区别？',
  '用两轮聊天举个例子。',
  '第二轮到底能省哪些计算？',
  '如果我修改上条回复呢？',
  '缓存能让生成本身变快吗？',
  '换成 MoE 模型，为什么会卡在读盘？',
  '用内存能解决吗？',
  '说回刚才的聊天，你会重点测哪两个指标？',
  '最后按优先级给我三条优化建议。'
 ]
};
