# Pending auto lessons (not promoted yet)

- **[planning]** 打开 WPS 新建成绩单表格模版任务失败，超过最大步数（16/15）被判定 TIMEOUT
  - cause: 规划与校验机制失配：latest_plan 只包含保存对话框的 3 步（点击保存→输入文件名→点击保存），缺少“新建表格/写入成绩单内容”的前置步骤，导致执行器在保存对话框附近反复点击/按键；同时校验规则 state_changed/send_text_visible 多次返回 UNKNOWN 且 noul 低于阈值，触发 10 次 spec_rollback 与 1 次 spec_sync_fallback(target_miss)，步数被回滚重试耗尽，最终 steps_used=16 > max_steps=15。
  - fix: 1) 规划阶段先确认目标应用已打开且处于可编辑文档状态，再生成“新建/打开表格→填写表头与内容→另存为”的完整步骤序列，禁止只规划保存对话框步骤；2) 对保存对话框类操作使用明确的候选定位（文件名输入框、保存按钮）并在校验规则中优先使用 type_text_axvalue 等强规则，避免 state_changed 在对话框场景返回 UNKNOWN；3) 当连续出现 spec_rollback 且 noul 持续低于阈值时，应触发重新规划/重新截图定位，而不是在同一位置重复点击；4) 为保存类任务设置合理的 max_steps 预算或提前终止条件，避免回滚循环耗尽步数。
  - lesson: 规划必须覆盖从打开应用到保存的完整链路；校验规则持续 UNKNOWN 时应重新规划而非原地重试，否则回滚会耗尽步数预算。
  - seen ×1, conf=0.80, signature=`bf97a505e1c5`
- **[verification_rule]** 任务「帮我完善表格」在 12 步后失败，最终报「DeepSeek 决策无效：none」，表格内容未完成保存
  - cause: 校验规则与超前推理（speculation）冲突：step_002 规则 state_changed 判 PASS 但 noul=0.35 不认可，被按 noul<θ_verify=0.60 判失败并触发 spec_rollback；随后 step_005~007、009~011 的 press_key（保存/快捷键）均因规则 UNKNOWN 且 noul 仅 0.15~0.35 被判失败，反复回滚到 step_002/004，导致同一动作重试 3 次仍无法推进；最终决策 API 返回空动作（none），归因 DECISION_WRONG。本质是校验器对无状态变化的按键动作缺乏可判定规则，且 noul 阈值与规则优先策略互相矛盾，使合法步骤被反复否决、计划无法前进。
  - fix: 模型建议涉及放宽/跳过校验或安全规则，已拒绝；正确方向是改进候选定位、观测证据与安全重试/重规划，而不是降低校验门槛。
  - lesson: 
  - seen ×1, conf=0.30, signature=`fc73879d43fc`
- **[verification_rule]** 任务“重新做一下成绩表”执行完计划后仍判定失败，成绩表未成功完成/保存
  - cause: 计划只包含“在现有成绩表下方追加一条记录并保存”，未覆盖“重新制作一份成绩表”的完整目标；且执行中多次 type_text 后 AXValue 校验不包含期望文本（step_004~006 连续失败并回滚），保存步骤（step_009~011）state_changed 规则 UNKNOWN、noul 低分，最终完成检查未通过，归因 VERIFY_WRONG
  - fix: 1) 对表格类任务，计划应显式包含新建/清空表格、写入表头与全部数据行、保存并校验文件内容，而不是仅在现有表末尾追加；2) 向表格单元格输入文本时，type_text 后应通过读取单元格/表格 AX 值或截图 OCR 校验实际内容，若 AXValue 不可读则改用可读控件或直接粘贴后重新读取确认，连续 2 次校验失败即回滚并重新定位目标单元格，不要重复同一动作 3 次；3) 保存动作需以文件修改时间/保存对话框消失/标题无未保存标记等可观测信号作为完成条件，避免仅凭 state_changed 弱规则判定通过
  - lesson: 表格写入类任务必须用可读的单元格内容校验输入结果，且计划要覆盖“新建+表头+数据+保存”全流程，不能只追加一行就视为完成
  - seen ×1, conf=0.78, signature=`650c5c10457f`
