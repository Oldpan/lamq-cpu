// Same inputs as v14/bench.mjs. All are single-turn requests.
export const prompts={
  code:'Write a short Python function that counts the unique characters in a string. Include tests.',
  svg:'使用 svg 画一个鹈鹕骑自行车',
  zh:'请用通俗中文向一位刚入门的工程师解释 MoE 模型。请用三个具体例子分别说明路由器、共享专家、冷专家的作用，并给出两个可能影响推理速度的因素。每个例子请写一段完整的解释。',
  table:'Analyze these observations and write a paragraph explaining trends and outliers. Include each row ID and the exact numeric values in your explanation.\n'+Array.from({length:16},(_,i)=>'R'+(100+i)+' | latency_ms = '+(30+i*47%169)).join('\n')
};
