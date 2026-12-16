const assert = require('node:assert/strict');
const fs = require('node:fs');
const { chromium } = require('playwright');
const railOnly = process.argv.includes('--rail-only');

const baseURL = new URL(process.env.ECHOMIND_HOSPITAL_URL || 'http://127.0.0.1:8012');
const context = { campus: 'east', department: 'general' };
const time = '09:00';
const bookingTime = page => page.locator('#booked-slot');
const button = (page, name) => page.getByRole('button', { name, exact: true });
const dayAfter = (date, days) => new Date(Date.parse(date) + days * 86400000).toISOString().slice(0, 10);

async function json(response, expected = 200) {
  const body = await response.json();
  assert.equal(response.status(), expected, JSON.stringify(body));
  assert.ok((body.trace || []).every(step => (step.model_calls ?? 0) === 0),
    'Browser acceptance must not invoke a model');
  return body;
}

async function click(page, control, route, expected = 200) {
  const [response] = await Promise.all([
    page.waitForResponse(item => item.request().method() === 'POST' && new URL(item.url()).pathname.endsWith(`/${route}`)),
    control.click(),
  ]);
  const result = await json(response, expected);
  await page.waitForFunction(() => document.querySelector('#status').textContent !== '正在处理…');
  return result;
}

async function query(page, date) {
  await page.locator('input[type=date]').fill(date);
  return click(page, button(page, '查询号源'), 'search');
}

async function book(page, date) {
  await query(page, date);
  await click(page, button(page, `选择 ${time}`), 'select');
  const { appointment } = await click(page, button(page, '确认模拟预约'), 'confirm');
  assert.equal(appointment.status, 'confirmed');
  return appointment;
}

async function assertTimeline(page, actions) {
  const rows = page.locator('#booking-history-list [data-action]');
  await rows.last().waitFor();
  assert.deepEqual(await rows.evaluateAll(items => items.map(row => row.dataset.action)), actions);
}

function assertIntegrated(report) {
  if (railOnly || process.env.ECHORAIL_EXPECT_HARNESS === 'true') {
    assert.equal(report.harness?.status, 'completed');
    assert.equal(report.harness.tool_calls, 2);
    assert.ok(report.trace.some(step => step.stage === 'harness'));
  }
  const step = stage => report.trace.find(item => item.stage === stage);
  if (railOnly) {
    assert.equal(step('route').intent, 'reschedule');
    assert.ok(report.citations.some(guide => guide.id === 'reschedule'));
    assert.ok(report.trace.some(item => item.stage === 'tool' && item.name === 'reschedule_booking'));
    return;
  }
  assert.equal(step('route').runtime, 'echomind_agent_orchestrator');
  assert.equal(step('route').provider, 'local_deterministic');
  assert.equal(step('route').orchestration_backend, 'langgraph');
  assert.equal(step('route').execution_backend, 'langchain');
  assert.ok(step('route').skills.length > 0);
  assert.equal(step('route').model_calls, 0);
  assert.equal(step('route').intent, 'reschedule');
  assert.equal(step('retrieve').backend, 'mcp-stdio');
  assert.equal(step('retrieve').status, 'matched');
  assert.equal(step('working_memory').backend, 'redis');
  assert.equal(step('working_memory').status, 'ok');
  assert.ok(step('working_memory').prior_turns >= 1);
  assert.equal(step('protocol').status, 'structured_valid');
  assert.ok(report.citations.some(guide => guide.id === 'reschedule'));
  assert.ok(report.trace.some(item => item.stage === 'tool' && item.name === 'reschedule_booking'));
}

function checkProvider(health) {
  assert.equal(health.simulation, true);
  if (railOnly) {
    assert.equal(health.mode, 'offline');
    assert.equal(health.harness, 'echorail');
    assert.equal(health.chat_provider, undefined);
    return 'offline';
  }
  assert.equal(health.mode, 'integrated');
  assert.equal(health.stack?.knowledge, 'mcp-stdio');
  assert.ok(health.stack?.mcp_protocol_version, 'MCP handshake required');
  const provider = health.chat_provider ?? 'local';
  assert.ok(['local', 'deepseek'].includes(provider), 'Unknown chat provider');
  const expected = process.env.ECHOMIND_HOSPITAL_EXPECT_PROVIDER;
  if (expected) assert.equal(provider, expected, 'Browser acceptance provider mismatch');
  return provider;
}

async function main() {
  assert.ok(['http:', 'https:'].includes(baseURL.protocol) &&
    ['127.0.0.1', 'localhost', '[::1]'].includes(baseURL.hostname) &&
    baseURL.href === `${baseURL.origin}/`, 'Use a loopback origin for the simulated hospital demo');

  const browser = await chromium.launch({ channel: process.env.ECHOMIND_BROWSER_CHANNEL || undefined });
  const sessions = new Set();
  const pageErrors = [];
  let http;

  function remember(sessionId) {
    const path = `/sessions/${sessionId}`;
    sessions.add(path);
    return path;
  }

  async function makePage(browserContext) {
    const page = browserContext ? await browserContext.newPage() : await browser.newPage({ baseURL: baseURL.origin });
    page.on('pageerror', error => pageErrors.push(error.message));
    const [response, navigation] = await Promise.all([
      page.waitForResponse(item => item.request().method() === 'POST' && new URL(item.url()).pathname === '/sessions'),
      page.goto('/'),
    ]);
    assert.equal(navigation.status(), 200);
    const session = remember((await json(response, 201)).session_id);
    await page.getByRole('combobox', { name: '院区' }).selectOption(context.campus);
    await page.getByRole('combobox', { name: '科室' }).selectOption(context.department);
    return { page, session };
  }

  try {
    http = (await browser.newContext({ baseURL: baseURL.origin })).request;
    const provider = checkProvider(await json(await http.get('/health')));
    const catalog = await json(await http.get('/catalog'));
    const newSession = async () => remember((await json(await http.post('/sessions'), 201)).session_id);
    const monitor = await newSession();
    const search = async (session, date, campus = context.campus) =>
      json(await http.post(`${session}/search`, { data: { ...context, campus, date } }));
    const inventory = async (date, campus = context.campus, at = time) =>
      (await search(monitor, date, campus)).slots.find(slot => slot.time === at).remaining;

    const dates = [];
    for (let offset = 2; dates.length < 3; offset++) {
      const date = dayAfter(catalog.today, offset);
      if (date > catalog.latest_date) break;
      if (await inventory(date) === 1) dates.push(date);
    }
    assert.equal(dates.length, 3, 'Need three dates with an unused one-capacity slot');
    const [originalDate, newDate, contestedDate] = dates;

    const patientContext = await browser.newContext({ baseURL: baseURL.origin });
    const { page: initialPatient, session: patientSession } = await makePage(patientContext);
    let patient = initialPatient;
    const { page: competitor } = await makePage();
    await query(patient, originalDate);
    await patient.getByRole('textbox', { name: '变更条件或查询规则' }).fill('那改到明天');
    const followUp = await click(patient, button(patient, '发送'), 'chat');
    const tomorrow = dayAfter(catalog.today, 1);
    assert.deepEqual(followUp.context, { ...context, date: tomorrow });
    assert.equal(await patient.locator('input[type=date]').inputValue(), tomorrow);
    assert.ok(followUp.slots.length > 0 && followUp.slots.every(slot => slot.date === tomorrow));
    if (railOnly) assert.equal(followUp.trace.find(item => item.stage === 'memory').backend, 'in_memory');
    else assert.equal(followUp.trace.find(item => item.stage === 'working_memory').backend, 'redis');
    console.log('PASS: a follow-up date change keeps campus and department and refreshes the slots');

    const original = await book(patient, originalDate);
    await assertTimeline(patient, ['confirm']);
    assert.equal(original.history[0].from_slot, null);
    assert.equal(original.history[0].to_slot.id, original.slot.id);
    assert.equal(await inventory(originalDate), 0);

    await button(patient, '改期').click();
    await query(patient, newDate);
    await click(patient, button(patient, `选择 ${time}`), 'select');
    assert.match(await bookingTime(patient).innerText(), new RegExp(originalDate));
    assert.equal(await inventory(originalDate), 0);
    assert.equal(await inventory(newDate), 1);
    const changed = await click(patient, button(patient, '确认改期'), 'reschedule');
    assertIntegrated(changed);
    const moved = changed.appointment;
    assert.equal(moved.id, original.id);
    assert.equal(moved.status, 'confirmed');
    assert.equal(moved.slot.date, newDate);
    assert.equal(moved.history[1].from_slot.id, original.slot.id);
    assert.equal(moved.history[1].to_slot.id, moved.slot.id);
    assert.equal(await inventory(originalDate), 1);
    assert.equal(await inventory(newDate), 0);

    await patient.reload();
    await assertTimeline(patient, ['confirm', 'reschedule']);
    assert.match(await bookingTime(patient).innerText(), new RegExp(newDate));
    const moveText = await patient.locator('#booking-history-list [data-action=reschedule]').innerText();
    assert.match(moveText, new RegExp(originalDate));
    assert.match(moveText, new RegExp(newDate));
    console.log('PASS: successful reschedule swaps inventory and preserves old/new history on reload');

    await patient.close();
    const reopened = await makePage(patientContext);
    assert.notEqual(reopened.session, patientSession);
    assert.equal((await json(await http.get(reopened.session))).appointment, null);
    patient = reopened.page;
    const [restoreResponse] = await Promise.all([
      patient.waitForResponse(item => item.request().method() === 'GET' &&
        new URL(item.url()).pathname === patientSession),
      patient.getByRole('button', { name: '恢复预约', exact: true }).click(),
    ]);
    assert.deepEqual((await json(restoreResponse)).appointment, moved);
    await assertTimeline(patient, ['confirm', 'reschedule']);
    assert.match(await bookingTime(patient).innerText(), new RegExp(newDate));
    assert.equal(await competitor.getByRole('button', { name: '恢复预约', exact: true }).count(), 0);
    console.log('PASS: reopening restores the same booking only on this browser');

    await button(patient, '改期').click();
    await query(patient, contestedDate);
    await click(patient, button(patient, `选择 ${time}`), 'select');
    const winner = await book(competitor, contestedDate);
    assert.notEqual(winner.id, original.id);
    const failure = await click(patient, button(patient, '确认改期'), 'reschedule', 409);
    assert.match(failure.detail, /原预约仍有效/);
    await patient.waitForFunction(() => document.querySelector('#status').textContent.includes('原预约仍有效'));
    assert.match(await bookingTime(patient).innerText(), new RegExp(newDate));
    assert.equal(await patient.locator('#receipt-status').textContent(), '已确认');
    await assertTimeline(patient, ['confirm', 'reschedule']);
    const retained = (await json(await http.get(patientSession))).appointment;
    assert.deepEqual(retained, moved);
    assert.equal(await inventory(newDate), 0);
    assert.equal(await inventory(contestedDate), 0);
    console.log('PASS: second session takes the last slot; original appointment, history and inventory are preserved');

    await button(patient, '退出改期').click();
    const cancelled = (await click(patient, button(patient, '取消预约'), 'cancel')).appointment;
    assert.equal(cancelled.status, 'cancelled');
    assert.equal(cancelled.history[2].from_slot.id, moved.slot.id);
    assert.equal(cancelled.history[2].to_slot, null);
    await assertTimeline(patient, ['confirm', 'reschedule', 'cancel']);
    await click(competitor, button(competitor, '取消预约'), 'cancel');
    assert.equal(await inventory(newDate), 1);
    assert.equal(await inventory(contestedDate), 1);
    console.log('PASS: cancellation is shown on the receipt and releases the expected slots');
    await patient.close();
    const afterCancellation = await makePage(patientContext);
    assert.equal(await afterCancellation.page.getByRole('button', { name: '恢复预约', exact: true }).count(), 0);
    if (railOnly) {
      assert.deepEqual(pageErrors, []);
      console.log('PASS: EchoRail offline browser subset (in-memory simulator, no integrated-stack assertions)');
      return;
    }

    const enableMemory = '启用跨会话记忆';
    const disableMemory = '清除并关闭跨会话记忆';
    const memoryHeading = '常用条件与历史摘要';
    const makeChat = async (panel, message) => {
      await panel.getByRole('textbox', { name: '变更条件或查询规则' }).fill(message);
      return click(panel, button(panel, '发送'), 'chat');
    };
    const savedPage = afterCancellation.page;
    await savedPage.getByText(memoryHeading, { exact: true }).click();
    await button(savedPage, enableMemory).click();
    await button(savedPage, disableMemory).waitFor();
    await savedPage.getByRole('combobox', { name: '科室' }).selectOption('dental');
    await query(savedPage, originalDate);
    await savedPage.close();
    const nextVisit = await makePage(patientContext);
    await nextVisit.page.getByText(memoryHeading, { exact: true }).click();
    await nextVisit.page.getByText('已保存 1 条跨会话行政记录', { exact: false }).waitFor();
    const foundHistory = await makeChat(nextVisit.page, '上次查口腔科是哪天？');
    assert.match(foundHistory.message, /口腔科/);
    assert.ok(foundHistory.message.includes(originalDate));
    assert.equal(foundHistory.context.department, null);
    assert.equal(foundHistory.appointment, null);
    const separateVisit = await makePage();
    const missingHistory = await makeChat(separateVisit.page, '上次查口腔科是哪天？');
    assert.match(missingHistory.message, /还没有可回查/);
    await button(nextVisit.page, disableMemory).click();
    await nextVisit.page.getByText('跨会话记忆已清除并关闭。', { exact: true }).waitFor();
    assert.match((await makeChat(nextVisit.page, '上次查口腔科是哪天？')).message, /还没有可回查/);
    console.log('PASS: browser memory is opt-in, recovers safe search history only in its own browser, and clears on opt-out');

    const memoryAccount = '跨设备演示记忆';
    await nextVisit.page.getByText(memoryAccount, { exact: true }).click();
    await button(nextVisit.page, '创建演示记忆账号').click();
    const newKey = nextVisit.page.getByRole('textbox', { name: '新建访问码' });
    await newKey.waitFor();
    const accountKey = await newKey.inputValue();
    await nextVisit.page.getByRole('combobox', { name: '科室' }).selectOption('dental');
    await query(nextVisit.page, originalDate);
    await query(nextVisit.page, newDate);
    await nextVisit.page.getByRole('combobox', { name: '科室' }).selectOption('general');
    await query(nextVisit.page, contestedDate);
    if (provider === 'local') {
      const [response] = await Promise.all([
        nextVisit.page.waitForResponse(item => new URL(item.url()).pathname === '/memory/profile/refresh'),
        button(nextVisit.page, '更新预约偏好画像').click(),
      ]);
      const profile = await json(response);
      assert.equal(profile.status, 'local');
      assert.equal(profile.model_calls, 0);
      await nextVisit.page.getByText('当前使用本地统计。', { exact: true }).waitFor();
    }
    await separateVisit.page.getByText(memoryHeading, { exact: true }).click();
    await separateVisit.page.getByText(memoryAccount, { exact: true }).click();
    await separateVisit.page.getByLabel('记忆访问码').fill(accountKey);
    await button(separateVisit.page, '连接演示记忆').click();
    await separateVisit.page.getByText('已连接演示记忆。', { exact: true }).waitFor();
    const crossDevice = await makeChat(separateVisit.page, '我上回找过牙科，当时是哪天？');
    assert.ok(crossDevice.message.includes(newDate));
    assert.equal(crossDevice.trace.find(step => step.stage === 'history_memory').recall_backend, 'chromadb');
    assert.equal(crossDevice.appointment, null);
    if (provider === 'local') {
      await makeChat(nextVisit.page, '西院区口腔科初诊报到要带什么？');
      const laterGuide = await makeChat(separateVisit.page, '初诊要带什么？');
      const remembered = laterGuide.trace.find(step => step.stage === 'route');
      assert.ok(remembered.memory_summary_count >= 1, 'Authorized dialogue summary reached the later Agent');
      assert.equal(laterGuide.context.department, null);
      assert.equal(laterGuide.appointment, null);
      await separateVisit.page.getByText(/咨询「.*」指南/).first().waitFor();
    }
    const detail = await json(await http.get(separateVisit.session + '/trace/tool/' + crossDevice.request_id));
    assert.equal(detail.request_id, crossDevice.request_id);
    assert.ok(detail.trace.some(item => item.stage === 'route'));
    await button(separateVisit.page, '清除跨设备记忆').click();
    await separateVisit.page.getByText('跨设备记忆已清除。', { exact: true }).waitFor();
    assert.match((await makeChat(separateVisit.page, '上次查口腔科是哪天？')).message, /还没有可回查/);
    console.log('PASS: an opt-in demo account recalls across independent browsers and past traces are session scoped');

    if (process.env.ECHOMIND_HOSPITAL_BROWSER_ADMIN_TOKEN_FILE) {
      assert.equal(provider, 'local', 'Operations fixtures require an isolated local-model instance');
      const token = fs.readFileSync(process.env.ECHOMIND_HOSPITAL_BROWSER_ADMIN_TOKEN_FILE, 'utf8').replace(/^\uFEFF/, '').trim();
      const headers = { Authorization: `Bearer ${token}` };
      const { page: operationsPage, session: operationsSession } = await makePage();
      await operationsPage.locator('#handoff-panel').waitFor();
      const published = await json(await http.post('/operations/knowledge/batch', { headers, data: {
        documents: [{title: '丁香走廊便民雨伞归还', content: '示例医院便民雨伞归还点设在丁香走廊。'}],
      }}));
      assert.ok(published.published.length);
      const guideReply = await makeChat(operationsPage, '丁香走廊便民雨伞怎么归还？');
      const imported = guideReply.citations.find(item => item.title === '丁香走廊便民雨伞归还');
      assert.ok(imported, 'MCP should return the published synthetic document');
      await operationsPage.getByText(imported.title, { exact: true }).waitFor();
      assert.equal((await json(await http.get('/guides/' + imported.id))).text, imported.text);

      const collecting = await makeChat(operationsPage, '抢号失败，帮我核对一下号源');
      assert.equal(collecting.handoff.status, 'collecting_fields');
      await operationsPage.locator('#handoff-feedback').filter({hasText: '请在对话中补充查号条件'}).waitFor();
      const queued = await makeChat(operationsPage, '东院区口腔科明天');
      assert.equal(queued.handoff.id, collecting.handoff.id);
      assert.equal(queued.handoff.status, 'waiting_review');
      await operationsPage.reload();
      await operationsPage.getByText('等待模拟人工复核', { exact: true }).waitFor();
      await json(await http.post('/operations/handoffs/' + queued.handoff.id + '/review', { headers, data: {
        decision: 'continue', revision: queued.handoff.revision,
      }}));
      await button(operationsPage, '刷新复核状态').click();
      const continued = await click(operationsPage, button(operationsPage, '继续办理任务'), 'resume');
      assert.equal(continued.status, 'completed');
      assert.equal((await json(await http.get(operationsSession))).appointment, null);
      console.log('PASS: an imported guide renders its source, and an automatic handoff collects fields and resumes after page reload');
    }

    const available = (await search(monitor, contestedDate)).slots;
    const fillers = [];
    for (const slot of available) {
      for (let seat = 0; seat < slot.remaining; seat++) {
        const session = await newSession();
        await search(session, contestedDate);
        await json(await http.post(`${session}/select`, { data: { slot_id: slot.id } }));
        const { appointment } = await json(await http.post(`${session}/confirm`, { data: { slot_id: slot.id } }));
        fillers.push({ session, bookingId: appointment.id });
      }
    }

    const { page: alternativePage, session: alternativeSession } = await makePage();
    const full = await query(alternativePage, contestedDate);
    assert.ok(full.slots.every(slot => slot.remaining === 0));
    assert.deepEqual(full.context, { ...context, date: contestedDate });
    assert.equal(full.selected_slot, null);
    assert.equal(full.appointment, null);
    assert.ok(full.alternative_slots.length > 0);
    assert.ok(full.alternative_slots.every(slot => slot.campus === 'west' &&
      slot.department === context.department && slot.date === contestedDate && slot.remaining > 0));
    const alternative = full.alternative_slots[0];
    await alternativePage.locator('#alternatives').waitFor();
    const selection = await click(alternativePage,
      alternativePage.locator(`#alternative-slots button[data-slot-id="${alternative.id}"]`), 'select');
    assert.deepEqual(selection.context, { campus: alternative.campus, department: context.department, date: contestedDate });
    assert.equal(selection.selected_slot.id, alternative.id);
    assert.equal(selection.appointment, null);
    assert.equal(await alternativePage.locator('select[name=campus]').inputValue(), alternative.campus);
    assert.equal(await inventory(contestedDate, alternative.campus, alternative.time), alternative.remaining);
    const bookedAlternative = (await click(alternativePage, button(alternativePage, '确认模拟预约'), 'confirm')).appointment;
    assert.equal(bookedAlternative.slot.id, alternative.id);
    assert.equal(await inventory(contestedDate, alternative.campus, alternative.time), alternative.remaining - 1);
    const alternativeAfterConfirm = (await json(await http.get(alternativeSession))).appointment;
    assert.equal(alternativeAfterConfirm.id, bookedAlternative.id);
    await click(alternativePage, button(alternativePage, '取消预约'), 'cancel');
    assert.equal(await inventory(contestedDate, alternative.campus, alternative.time), alternative.remaining);
    for (const { session, bookingId } of fillers) {
      await json(await http.post(`${session}/cancel`, { data: { booking_id: bookingId } }));
    }
    assert.deepEqual((await search(monitor, contestedDate)).slots, available);
    console.log('PASS: a full day offers matching cross-campus times; selection leaves confirmation to the user');
    assert.deepEqual(pageErrors, []);
    console.log(`PASS: ${provider} configuration verified with zero model calls on browser flows`);
  } finally {
    try {
      for (const session of sessions) {
        try {
          const { appointment } = await json(await http.get(session));
          if (appointment?.status === 'confirmed') {
            await json(await http.post(`${session}/cancel`, { data: { booking_id: appointment.id } }));
          }
        } catch (error) {
          console.error(`Could not check or release the test appointment for ${session}:`, error.message);
          process.exitCode = 1;
        }
      }
    } finally {
      await browser.close();
    }
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
