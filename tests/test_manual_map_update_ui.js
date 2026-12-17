// Execute the actual task-card/submission code with an isolated DOM facade.
// No browser, server, camera, model service or robot is contacted.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const page = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'vision', 'robot_web_page.html'), 'utf8');
const script = page.slice(page.indexOf('<script>') + '<script>'.length, page.lastIndexOf('</script>'));
new vm.Script(script); // Also parse the full inline application JavaScript.
assert.doesNotMatch(page, /taskMapUpdateHint|仅当前会话；成功后手动选择更新，不点击不上传/);
assert.match(page, /id="taskMapUpdateEnabled"/);
assert.match(page, /id="taskMapUpdateInterval"/);

class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.handlers = {}; }
  append(...children) { this.children.push(...children); }
  addEventListener(event, callback) { this.handlers[event] = callback; }
}
const submitted = [];
const context = vm.createContext({
  document: {createElement: tag => new Element(tag), createTextNode: text => ({textContent:text})},
  navigator: {onLine:true},
  mapUpdateReadiness: {ready:true}, mapUpdateSubmissions: new Set(),
  activeId:'conversation_a', conversations:[], composerStatus:{textContent:''},
  renderMessages: () => {}, saveConversations: () => {},
  api: async (url, payload) => {
    submitted.push({url, payload});
    return {map_update:{task_id:payload.task_id, turn_id:payload.turn_id, status:'queued'}};
  },
});
const cardStart = page.indexOf('    if (task.map_update) {');
const cardEnd = page.indexOf("    if (task.kind !== 'find_object') {", cardStart);
assert(cardStart >= 0 && cardEnd > cardStart);
const submitStart = page.indexOf('  async function submitTaskMapUpdate(task) {');
const submitEnd = page.indexOf('  async function confirmWelcomeGuest(', submitStart);
assert(submitStart >= 0 && submitEnd > submitStart);
vm.runInContext('function renderUpdate(tool, task) {\n' + page.slice(cardStart, cardEnd) + '\n}\n' +
  page.slice(submitStart, submitEnd), context);

const task = {id:'robot_task_a', conversation_id:'conversation_a', turn_id:'dialogue_turn_a',
  status:'succeeded', map_update:{status:'awaiting_selection', frame_count:7}};
function buttons(value) {
  const tool = new Element('section');
  context.renderUpdate(tool, value);
  return tool.children.flatMap(child => child.children).filter(child => child.tag === 'button');
}

async function main() {
  assert.equal(buttons(task)[0].textContent, '更新拟物体地图');
  assert.equal(buttons(task)[0].disabled, false);
  for (const status of ['capturing', 'awaiting_selection', 'queued', 'uploading', 'building', 'blocked', 'failed']) {
    const card = new Element('section');
    const update = {status, frame_count:20, error:'未配准：camera profile mismatch',
      capture_warning:'未得到足够新鲜且同步的RGB-D帧', arrival_capture:{status:'saved'}};
    const value = {...task, map_update:update};
    context.renderUpdate(card, value);
    assert.doesNotMatch(card.children[0].textContent, /未配准|profile mismatch|未得到足够新鲜|采集提示/);
    assert.match(card.children[0].textContent, /20组RGB-D.*已补存到点停稳画面.*更新遇到问题/);
    if (status === 'failed') assert.match(card.children[0].textContent, /地图更新失败/);
    if (status === 'queued') assert.match(card.children[0].textContent, /已选择更新，等待上传/);
    if (status === 'awaiting_selection') assert.match(card.children[0].textContent, /已保存，未提交更新/);
    assert.equal(update.error, '未配准：camera profile mismatch'); // Diagnostics remain intact.
    assert.equal(update.capture_warning, '未得到足够新鲜且同步的RGB-D帧');
  }
  const warningCard = new Element('section');
  context.renderUpdate(warningCard, {...task, map_update:{status:'awaiting_selection', frame_count:20,
    capture_warning:'未得到足够新鲜且同步的RGB-D帧'}});
  assert.doesNotMatch(warningCard.children[0].textContent, /RGB-D帧|更新遇到问题|采集提示/);
  assert.equal(warningCard.children[0].children.find(node => node.tag === 'button').disabled, false);
  const comparedCard = new Element('section');
  context.renderUpdate(comparedCard, {...task, map_update:{status:'waiting_apply',
    comparison:{scope:'whole_task_route', frame_count:13,
      summary:{added:2, updated:4, restored:1, archived:1, suspected_missing:2, deferred:3}}}});
  const comparison = comparedCard.children[0].children.find(child => child.tag === 'details');
  assert.match(comparison.children[0].textContent, /整条路线地图对比.*13/);
  assert.match(comparison.children[1].textContent, /新增 2.*更新 4.*确认缺失并归档 1.*疑似缺失 2/);
  assert.match(comparison.children[1].textContent, /被遮挡.*保留/);
  assert.equal(submitted.length, 0); // Rendering is not permission to upload.
  for (const status of ['running', 'canceled', 'error', 'not_found', 'anomaly']) {
    assert.equal(buttons({...task, status}).length, 0);
  }
  for (const status of ['capturing', 'retained', 'failed', 'blocked', 'uploading', 'building']) {
    assert.equal(buttons({...task, map_update:{status}}).length, 0);
  }
  const diagnostic = {...task, map_update:{status:'validation_saved', frame_count:8, capture_mode:'validation_only'}};
  assert.equal(buttons(diagnostic).length, 0);
  assert.equal(buttons({...diagnostic, map_update:{...diagnostic.map_update, status:'awaiting_selection'}}).length, 0);
  const diagnosticCard = new Element('section');
  context.renderUpdate(diagnosticCard, diagnostic);
  assert.match(diagnosticCard.children[0].textContent, /验证数据已保存.*待复核/);
  const collectingCard = new Element('section');
  context.renderUpdate(collectingCard, {...diagnostic, map_update:{...diagnostic.map_update, status:'capturing'}});
  assert.match(collectingCard.children[0].textContent, /验证数据采集中.*不上传/);
  for (const [status, text] of [['waiting', '等待停稳后补拍'], ['saved', '已补存到点停稳画面'],
                              ['skipped', '到点补拍未通过']]) {
    const card = new Element('section');
    context.renderUpdate(card, {...diagnostic, map_update:{...diagnostic.map_update, arrival_capture:{status}}});
    assert.ok(card.children[0].textContent.includes(text));
    assert.equal(buttons({...diagnostic, map_update:{...diagnostic.map_update, arrival_capture:{status}}}).length, 0);
  }
  context.mapUpdateReadiness = {ready:false, reason:'标定待确认'};
  assert.equal(buttons(task)[0].disabled, true);
  assert.equal(buttons(task)[0].title, '标定待确认');
  context.mapUpdateReadiness = {ready:true};
  context.navigator.onLine = false;
  assert.equal(buttons(task)[0].disabled, true);
  context.navigator.onLine = true;

  const other = {taskId:'other_task', task:{id:'other_task'}};
  const message = {taskId:task.id, task:{...task}};
  context.conversations = [{id:'conversation_a', messages:[message, other]},
    {id:'conversation_b', messages:[{taskId:task.id, task:{...task}}]}];
  await buttons(task)[0].handlers.click();
  assert.equal(submitted.length, 1);
  assert.equal(submitted[0].url, '/api/map-updates/submit');
  assert.equal(submitted[0].payload.task_id, task.id);
  assert.equal(submitted[0].payload.conversation_id, task.conversation_id);
  assert.equal(submitted[0].payload.turn_id, task.turn_id);
  assert.equal(message.task.map_update.status, 'queued');
  assert.equal(other.task.map_update, undefined);
  assert.equal(context.conversations[1].messages[0].task.map_update.status, 'awaiting_selection');

  let resolve;
  let count = 0;
  context.api = () => { count++; return new Promise(done => { resolve = done; }); };
  const pending = context.submitTaskMapUpdate(task);
  assert.equal(buttons(task)[0].disabled, true);
  await context.submitTaskMapUpdate(task);
  assert.equal(count, 1); // Concurrent/double clicks are coalesced in the UI.
  context.activeId = 'conversation_b';
  resolve({map_update:{status:'building'}});
  await pending;
  assert.equal(message.task.map_update.status, 'building');
  assert.equal(context.conversations[1].messages[0].task.map_update.status, 'awaiting_selection');
  assert.equal(context.mapUpdateSubmissions.size, 0);
  await context.submitTaskMapUpdate(task);
  assert.equal(count, 1); // A stale card cannot submit for another conversation.

  context.activeId = task.conversation_id;
  context.api = async () => { throw new Error('连接已断开'); };
  await context.submitTaskMapUpdate(task);
  assert.equal(context.mapUpdateSubmissions.size, 0);
  assert.equal(context.composerStatus.textContent, '连接已断开');
  assert.equal(buttons(task)[0].disabled, false); // Safe retry remains available.
  process.stdout.write('Manual map-update UI: rendering, ownership, double-click, switch and retry checks passed.\n');
}
main().catch(error => { process.stderr.write(error.stack + '\n'); process.exitCode = 1; });
