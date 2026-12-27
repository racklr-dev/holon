#include <vulkan/vulkan.h>
#include <stdio.h>
#include <string.h>
static VkInstance inst; static VkDevice dev; static VkQueue q; static VkCommandPool pool;
static VkPipeline pipe; static VkDescriptorSetLayout dsl;
static const uint32_t spv[] = {
0x07230203,0x00010000,0x00000038,0x00000000,
0x00020011,0x00000001,0x00020011,0x00000002,
0x00030004,0x00000040,0x00000000,
0x00060005,0x00000001,0x00000040,0x00000000,0x00000000,0x00000001,
0x0004000d,0x00000001,0x00000026,0x00000001,
0x00050041,0x00000011,0x00000027,0x00000004,0x00000015,
0x0004003b,0x00000011,0x00000012,0x00000004,
0x0004003b,0x00000011,0x00000013,0x00000008,
0x0004003b,0x00000011,0x00000014,0x0000000c,
0x0003003d,0x00000012,0x00000021,
0x0004003d,0x00000013,0x00000022,0x00000021,
0x00060041,0x00000015,0x00000023,0x00000014,0x00000022,0x00000021,
0x00050041,0x00000016,0x00000024,0x00000014,0x00000021,
0x00050041,0x00000017,0x00000025,0x00000014,0x00000024,
0x0004003d,0x00000017,0x00000028,0x00000026,
0x00050083,0x00000026,0x00000028,0x00000028,0x00000027,
0x00020033,0x00000026,
0x00010000 };
int vk_init(void){ VkApplicationInfo ai={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="vc"};
 VkInstanceCreateInfo ic={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};
 if(vkCreateInstance(&ic,0,&inst))return -1; fprintf(stderr,"inst ok\n");
 uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,0); VkPhysicalDevice pds[8]; if(n>8)n=8; vkEnumeratePhysicalDevices(inst,&n,pds); if(n==0)return -8; fprintf(stderr,"n=%u\n",n); VkPhysicalDevice pd=pds[0];
 float pr=0; VkDeviceQueueCreateInfo qc={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=0,.queueCount=1,.pQueuePriorities=&pr};
 VkDeviceCreateInfo dc={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.pQueueCreateInfos=&qc};
 if(vkCreateDevice(pd,&dc,0,&dev))return -2;
 vkGetDeviceQueue(dev,0,0,&q);
 VkCommandPoolCreateInfo pc={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
 if(vkCreateCommandPool(dev,&pc,0,&pool))return -3;
 VkDescriptorSetLayoutBinding b={.binding=0,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
 VkDescriptorSetLayoutCreateInfo dl={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=3,.pBindings=&b};
 if(vkCreateDescriptorSetLayout(dev,&dl,0,&dsl))return -4;
 VkPipelineLayoutCreateInfo pl={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&dsl};
 VkPipelineLayout lay; if(vkCreatePipelineLayout(dev,&pl,0,&lay))return -5;
 VkShaderModuleCreateInfo sm={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=sizeof spv,.pCode=spv};
 VkShaderModule mod; if(vkCreateShaderModule(dev,&sm,0,&mod))return -6;
 VkPipelineShaderStageCreateInfo st={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.pName="main"};
 st.module=mod;
 VkComputePipelineCreateInfo cp={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,.stage=st,.layout=lay};
 if(vkCreateComputePipelines(dev,0,1,&cp,0,&pipe))return -7;
 return 0; }
int vk_add(float*a,float*b,float*c,int n){(void)a;(void)b;(void)c;
 VkBufferCreateInfo bc={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=sizeof(float)*n,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
 VkDeviceMemory mo; VkMemoryRequirements mr; VkBuffer bufs[3];
 for(int i=0;i<3;i++){ vkCreateBuffer(dev,&bc,0,&bufs[i]); vkGetBufferMemoryRequirements(dev,bufs[i],&mr);
  VkMemoryAllocateInfo ma={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=mr.size};
  vkAllocateMemory(dev,&ma,0,&mo); vkBindBufferMemory(dev,bufs[i],mo,0); }
 VkDescriptorSet ds; VkDescriptorSetAllocateInfo da={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorSetCount=1,.pSetLayouts=&dsl};
 if(vkAllocateDescriptorSets(dev,&da,&ds))return -8;
 VkWriteDescriptorSet w[3]; for(int i=0;i<3;i++){ w[i]=(VkWriteDescriptorSet){.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=ds,.dstBinding=(uint32_t)i,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&bufs[i]}; }
 vkUpdateDescriptorSets(dev,3,w,0,0);
 VkCommandBufferAllocateInfo al={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=pool,.commandBufferCount=1};
 VkCommandBuffer cb; if(vkAllocateCommandBuffers(dev,&al,&cb))return -9;
 VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
 vkBeginCommandBuffer(cb,&bi);
 vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
 vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,0,0,1,&ds,0,0);
 vkCmdDispatch(cb,(n+63)/64,1,1);
 vkEndCommandBuffer(cb);
 VkSubmitInfo si={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cb};
 vkQueueSubmit(q,1,&si,0); vkQueueWaitIdle(q);
 return 0; }
