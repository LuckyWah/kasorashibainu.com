const MERCH_API_BASE=(window.MERCH_API_BASE||(["localhost","127.0.0.1","[::1]"].includes(location.hostname)?"http://127.0.0.1:8052":"https://api.kasorashibainu.com")).replace(/\/$/,"");
const checkoutCopy={
es:{"stripe": "Pagar con tarjeta", "or": "o", "loading": "Abriendo el pago seguro…", "paypalLoading": "Cargando PayPal…", "error": "No se pudo iniciar el pago. Revisa tus datos e inténtalo de nuevo.", "paypalError": "No se pudo iniciar PayPal. Inténtalo de nuevo."},
  en:{stripe:"Pay with card",or:"or",loading:"Opening secure checkout…",paypalLoading:"Loading PayPal…",error:"Payment could not be started. Please check your information and try again.",paypalError:"PayPal could not be started. Please try again."},
  ja:{stripe:"カードで支払う",or:"または",loading:"安全な決済画面を開いています…",paypalLoading:"PayPalを読み込んでいます…",error:"決済を開始できませんでした。入力内容をご確認のうえ、もう一度お試しください。",paypalError:"PayPalを開始できませんでした。もう一度お試しください。"},
  ko:{stripe:"카드로 결제",or:"또는",loading:"안전 결제를 여는 중…",paypalLoading:"PayPal 불러오는 중…",error:"결제를 시작할 수 없습니다. 입력 정보를 확인하고 다시 시도해 주세요.",paypalError:"PayPal을 시작할 수 없습니다. 다시 시도해 주세요."},
  "zh-Hant":{stripe:"信用卡付款",or:"或",loading:"正在開啟安全結帳…",paypalLoading:"正在載入PayPal…",error:"無法開始付款，請確認資料後再試一次。",paypalError:"無法啟動PayPal，請再試一次。"},
  "zh-Hans":{stripe:"银行卡付款",or:"或",loading:"正在打开安全结账…",paypalLoading:"正在加载PayPal…",error:"无法开始付款，请检查信息后重试。",paypalError:"无法启动PayPal，请重试。"}
};
const checkoutCurrency="USD";
let checkoutConfig=null,currentQuote=null,appliedCoupon=null,couponRevision=0,paymentBusy=false;
const checkoutForm=document.querySelector("#checkoutForm"),checkoutStatus=document.querySelector("#checkoutStatus"),stripeButton=document.querySelector("#stripeCheckoutButton"),paypalContainer=document.querySelector("#paypalButtonContainer");
const couponInput=document.querySelector("#couponCode"),applyCouponButton=document.querySelector("#applyCoupon"),couponStatus=document.querySelector("#couponStatus");
const usd=cents=>new Intl.NumberFormat("en-US",{style:"currency",currency:"USD"}).format(cents/100)+" USD";
function checkoutLanguage(){return purchasePicker.value||localStorage.getItem("kousuke-language")||"en";}
function checkoutWords(){return checkoutCopy[checkoutLanguage()]||checkoutCopy.en;}
function checkoutPayload(){const values=Object.fromEntries(new FormData(checkoutForm));return {...values,couponCode:appliedCoupon?.couponCode||"",quoteId:currentQuote?.quoteId||"",language:checkoutLanguage(),quantity:Number(values.quantity),acceptedTerms:document.querySelector("#acceptTerms").checked};}
function couponMessage(text,state=""){couponStatus.textContent=text;couponStatus.dataset.state=state;}
function showAppliedCoupon(){
  const key=appliedCoupon.freeShipping?"free_order_coupon":"coupon_applied";
  couponMessage(checkoutText(key,{percent:appliedCoupon.discountPercent}),"success");
}
function orderAmounts(){
  const count=Number(quantity.value),unitPrice=checkoutConfig?.productPrice?.amount||6500;
  const shipping=checkoutConfig?.shippingRates?.[countryPicker.value];
  const subtotal=unitPrice*(Number.isInteger(count)&&count>0?count:1);
  const discount=appliedCoupon?(appliedCoupon.unitDiscount||0)*(Number.isInteger(count)&&count>0?count:1):0;
  return {subtotal,discount,shipping,total:subtotal-discount+(appliedCoupon?.freeShipping?0:shipping||0)};
}
function renderTotal(){
  const amounts=orderAmounts();
  document.querySelector("#subtotal").textContent=usd(amounts.subtotal);
  document.querySelector("#discountRow").hidden=amounts.discount<=0;
  document.querySelector("#discountAmount").textContent=amounts.discount>0?"−"+usd(amounts.discount):"";
  document.querySelector("#shippingEstimate").textContent=amounts.shipping>0?usd(appliedCoupon?.freeShipping?0:amounts.shipping):countryPicker.value&&checkoutConfig?checkoutText("shipping_unavailable"):"—";
  document.querySelector("#total").textContent=amounts.shipping>0?usd(amounts.total):usd(amounts.subtotal-amounts.discount)+" + "+purchaseCopy[purchaseLanguage()].shipping;
  renderPaymentMethods();
}
const localPaymentLabels={
es:{"card": "Pagar con tarjeta", "wechat_pay": "Pagar con WeChat Pay", "alipay": "Pagar con Alipay"},
  en:{card:"Pay with card",wechat_pay:"Pay with WeChat Pay",alipay:"Pay with Alipay"},
  ja:{card:"カードで支払う",wechat_pay:"WeChat Payで支払う",alipay:"Alipayで支払う"},
  ko:{card:"카드로 결제",wechat_pay:"WeChat Pay로 결제",alipay:"Alipay로 결제"},
  "zh-Hant":{card:"信用卡付款",wechat_pay:"微信支付",alipay:"支付寶付款"},
  "zh-Hans":{card:"银行卡付款",wechat_pay:"微信支付",alipay:"支付宝付款"}
};
const freeOrderLabels={en:"Place order",es:"Realizar pedido",ja:"注文を確定",ko:"주문하기","zh-Hant":"送出訂單","zh-Hans":"提交订单"};
function renderPaymentMethods(){
  const freeOrder=appliedCoupon?.freeShipping;
  const methods=freeOrder?["card"]:(checkoutConfig?.paymentMethodsByCountry?.[countryPicker.value]||["card"]).filter(method=>method!=="paypal"||checkoutConfig?.paypalClientId);
  if(methods.includes("paypal")&&methods.includes("card")){methods.splice(methods.indexOf("paypal"),1);methods.splice(methods.indexOf("card")+1,0,"paypal");}
  const labels=localPaymentLabels[checkoutLanguage()]||localPaymentLabels.en;
  const buttons={card:stripeButton,wechat_pay:document.querySelector("#wechatPayButton"),alipay:document.querySelector("#alipayButton")};
  for(const [method,button] of Object.entries(buttons)){
    button.hidden=!methods.includes(method);button.disabled=paymentBusy||!(orderAmounts().shipping>0);
    button.style.order=String(methods.indexOf(method)*10);button.replaceChildren();
    if(method!=="card"){const icon=document.createElement("img");icon.src=`assets/payments/${method==="wechat_pay"?"wechatpay":"alipay"}.svg`;icon.alt="";button.appendChild(icon);}
    button.appendChild(document.createTextNode(freeOrder?(freeOrderLabels[checkoutLanguage()]||freeOrderLabels.en):labels[method]));
  }
  const paypalIndex=methods.indexOf("paypal"),divider=document.querySelector(".payment-divider");
  paypalContainer.hidden=paypalIndex<0;paypalContainer.style.order=String(paypalIndex*10);
  divider.hidden=true;
}
function invalidateQuote(){currentQuote=null;renderTotal();}
function translateCheckout(){
  const words=checkoutWords();document.querySelectorAll("[data-checkout-copy]").forEach(el=>el.textContent=words[el.dataset.checkoutCopy]);
  document.querySelector('label[for="couponCode"]').textContent=checkoutText("coupon_label");
  applyCouponButton.textContent=checkoutText("apply");document.querySelector("#discountRow span").textContent=checkoutText("discount");
  if(appliedCoupon)showAppliedCoupon();
  else if(couponStatus.dataset.state==="error")couponMessage("");
  checkoutStatus.textContent="";renderTotal();
}
async function api(path,options={}){
  let response;try{response=await fetch(`${MERCH_API_BASE}${path}`,{...options,headers:{"Content-Type":"application/json",...(options.headers||{})}});}catch(cause){throw Object.assign(new Error("Network error"),{code:"network_error"});}
  const data=await response.json().catch(()=>({}));
  if(!response.ok){throw Object.assign(new Error(typeof data.detail==="string"?data.detail:""),{code:response.status===422?"invalid_details":legacyCheckoutErrors[data.detail]||"request_error"});}
  return data;
}
function validCheckout(){
  if(!checkoutForm.reportValidity())return false;
  if(!(orderAmounts().shipping>0)){checkoutStatus.textContent=checkoutText("shipping_unavailable");return false;}
  return true;
}
async function preparePayment(method="card"){
  if(!validCheckout())throw Object.assign(new Error(""),{code:"invalid_details"});
  const payload=checkoutPayload();payload.paymentMethod=method;delete payload.quoteId;
  const fingerprint=JSON.stringify(payload),displayed=orderAmounts();
  const result=await api("/api/checkout/quote",{method:"POST",body:JSON.stringify(payload)});
  const latest=checkoutPayload();latest.paymentMethod=method;delete latest.quoteId;
  if(fingerprint!==JSON.stringify(latest))throw Object.assign(new Error(""),{code:"details_changed"});
  if(result.total!==displayed.total){
    checkoutConfig.shippingRates[payload.country]=result.shipping;
    checkoutConfig.productPrice.amount=result.subtotal/payload.quantity;
    if(appliedCoupon)appliedCoupon.unitDiscount=(result.discount-(appliedCoupon.freeShipping?result.shipping:0))/payload.quantity;
    renderTotal();throw Object.assign(new Error(""),{code:"details_changed"});
  }
  currentQuote=result;
  return {...checkoutPayload(),paymentMethod:method};
}
async function startStripe(event,method="card"){
  event.preventDefault();if(paymentBusy||!validCheckout())return;
  paymentBusy=true;renderTotal();checkoutStatus.textContent=checkoutWords().loading;
  try{const payload=await preparePayment(method);const data=await api("/api/checkout/stripe",{method:"POST",body:JSON.stringify(payload)});window.location.assign(data.url);}
  catch(error){checkoutStatus.textContent=localizedCheckoutError(error,"payment_error");}
  finally{paymentBusy=false;renderTotal();}
}
async function submitCheckout(event){
  if(!appliedCoupon?.freeShipping)return startStripe(event);
  event.preventDefault();if(paymentBusy||!validCheckout())return;
  paymentBusy=true;renderTotal();checkoutStatus.textContent="";
  try{
    const payload=currentQuote?{...checkoutPayload(),paymentMethod:"coupon"}:await preparePayment("coupon");
    const result=await api("/api/checkout/complete-free-order",{method:"POST",body:JSON.stringify(payload)});
    window.location.assign(`order-success.html?order_id=${encodeURIComponent(result.orderId)}&token=${encodeURIComponent(result.token)}`);
  }catch(error){checkoutStatus.textContent=localizedCheckoutError(error);}
  finally{paymentBusy=false;renderTotal();}
}
function loadPayPalScript(){
  if(!checkoutConfig?.paypalClientId){document.querySelector(".payment-divider").hidden=true;return;}
  renderPaymentMethods();
  const script=document.createElement("script");script.id="paypalSdk";
  script.src=`https://www.paypal.com/sdk/js?client-id=${encodeURIComponent(checkoutConfig.paypalClientId)}&currency=${checkoutCurrency}&intent=capture&components=buttons&disable-funding=card,credit,paylater,venmo`;
  script.setAttribute("data-namespace","paypal_sdk");script.onload=renderPayPal;
  script.onerror=()=>{checkoutStatus.textContent=checkoutWords().paypalError;};document.head.appendChild(script);
}
function renderPayPal(){
  if(!window.paypal_sdk?.Buttons)return;
  window.paypal_sdk.Buttons({fundingSource:window.paypal_sdk.FUNDING.PAYPAL,style:{shape:"rect",layout:"vertical",label:"paypal",tagline:false},
    createOrder:async()=>{
      if(paymentBusy)throw Object.assign(new Error(""),{code:"payment_started"});
      paymentBusy=true;renderTotal();
      try{const payload=await preparePayment("paypal");const data=await api("/api/checkout/paypal/order",{method:"POST",body:JSON.stringify(payload)});return data.id;}
      catch(error){paymentBusy=false;renderTotal();checkoutStatus.textContent=localizedCheckoutError(error,"payment_error");throw error;}
    },
    onApprove:async data=>{checkoutStatus.textContent=checkoutWords().loading;try{const result=await api("/api/checkout/paypal/capture",{method:"POST",body:JSON.stringify({orderID:data.orderID})});window.location.assign(`order-success.html?order_id=${encodeURIComponent(result.orderId)}&token=${encodeURIComponent(result.token)}`);}catch(error){checkoutStatus.textContent=localizedCheckoutError(error,"payment_error");}finally{paymentBusy=false;renderTotal();}},
    onCancel:()=>{paymentBusy=false;checkoutStatus.textContent="";renderTotal();},
    onError:error=>{paymentBusy=false;renderTotal();checkoutStatus.textContent=localizedCheckoutError(error,"payment_error");}
  }).render("#paypalButtonContainer");
}
async function initializeCheckout(){
  translateCheckout();
  try{checkoutConfig=await api("/api/checkout/config");setShippingCountries(checkoutConfig.shippingCountries||Object.keys(checkoutConfig.shippingRates||{}));renderTotal();loadPayPalScript();}
  catch(error){checkoutStatus.textContent=localizedCheckoutError(error);}
}
checkoutForm.noValidate=true;
checkoutForm.addEventListener("invalid",event=>{event.preventDefault();checkoutStatus.textContent=checkoutText(event.target.id==="acceptTerms"?"terms_required":"invalid_details");},true);
checkoutForm.addEventListener("submit",submitCheckout);
document.querySelectorAll("[data-stripe-method]").forEach(button=>button.addEventListener("click",event=>startStripe(event,button.dataset.stripeMethod)));
document.addEventListener("input",event=>{if(event.target.form===checkoutForm)invalidateQuote();});
document.addEventListener("change",event=>{if(event.target.form===checkoutForm)invalidateQuote();});
window.addEventListener("kousuke:language",()=>{invalidateQuote();translateCheckout();});
couponInput.addEventListener("input",()=>{couponRevision++;appliedCoupon=null;couponMessage("");invalidateQuote();});
couponInput.addEventListener("keydown",event=>{if(event.key==="Enter"){event.preventDefault();applyCouponButton.click();}});
applyCouponButton.addEventListener("click",async()=>{
  const code=couponInput.value.trim(),revision=++couponRevision;
  appliedCoupon=null;invalidateQuote();
  if(!code){couponMessage(checkoutText("enter_coupon"),"error");return;}
  applyCouponButton.disabled=true;couponMessage(checkoutText("validating_coupon"));
  try{const result=await api("/api/checkout/validate-coupon",{method:"POST",body:JSON.stringify({couponCode:code})});
    if(revision!==couponRevision)return;
    if(!result.valid)throw Object.assign(new Error(""),{code:"invalid_coupon"});
    appliedCoupon=result;invalidateQuote();showAppliedCoupon();
  }catch(error){if(revision===couponRevision)couponMessage(localizedCheckoutError(error,"coupon_error"),"error");}
  finally{applyCouponButton.disabled=false;}
});
initializeCheckout();
